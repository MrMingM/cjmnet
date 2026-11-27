"""Read-only cross-vehicle Radar audit, reusing frozen F0 detection and matching."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from v2xr_radar_gspr_complement_audit.common import F0, SEED, import_runtime
from v2xr_radar_gspr_complement_audit.observations import checked_radar
from v2xr_griq_experiments.features import occupied

WEATHERS = ("fog", "snow")
SOURCE = Path("/data/cjm/datasets/logs/v2xr-radar-gspr-complement-audit-v1")
BASE = ("distance", "area", "lidar", "lidar_cells", "radar", "radar_cells", "cav_total")
MULTI = ("support", "strongest")
SPATIAL = ("near", "share04", "share08", "cross_excess")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def cached(path, contract):
    h = digest(path)
    require(read(path.with_suffix(".done.json")) == {"contract": contract, "sha256": h},
            f"Cache hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["meta"].item())
        regions = archive["regions"] if "regions" in archive else None
        return meta, regions, h


def audit_tags(dataset):
    """Record real native vehicle IDs without mutating the data fed through the loader."""
    native = dataset.native
    native_read, native_project = native.retrieve_base_data, native.get_item_single_car
    identity, selected = {}, []

    def read_agents(*args, **kwargs):
        result = native_read(*args, **kwargs)
        base, scenario, timestamp = result
        identity.clear()
        selected.clear()
        for car, packet in base.items():
            require(packet["time_delay"] == 0, f"Unexpected nonzero delay {scenario}/{timestamp}/{car}")
            path = native.scenario_database[scenario][car][timestamp]["radar"]
            identity[id(packet)] = (str(car), str(Path(path).resolve()))
        return result

    def project(packet, *args, **kwargs):
        selected.append(identity[id(packet)])
        return native_project(packet, *args, **kwargs)

    def collate(batch):
        result = native.collate_batch_test(batch)
        result["audit_agents"] = tuple(selected)
        return result

    native.retrieve_base_data = read_agents
    native.get_item_single_car = project
    return collate


def point_stats(clouds, pooled_points, box):
    from collect import inside

    combined = clouds if pooled_points is None else pooled_points
    subset = combined[inside(combined, box), :3]
    if pooled_points is None:
        return len(subset), len(occupied(subset))
    per = [a[inside(a, box), :3] for a in clouds]
    counts = [len(p) for p in per]
    require(sum(counts) == len(subset), "Per-vehicle sum differs from pooled count")
    n = sum(v > 0 for v in counts)
    d = dict(radar=sum(counts), radar_cells=len(occupied(subset)), support=n,
             strongest=max(counts), per_cav=counts, near=0., share04=0, share08=0,
             cross_excess=0.)
    if n < 2:
        return d
    groups = [p[:, :2] for p in per if len(p)]
    for step, name in ((.4, "share04"), (.8, "share08")):
        seen = Counter()
        for p in groups:
            seen.update(set(map(tuple, np.floor(p / step).astype(np.int32))))
        d[name] = sum(v >= 2 for v in seen.values())
    close_pairs, pair_total, agreement = 0, 0, []
    for a, b in combinations(groups, 2):
        hit = cdist(a, b, metric="sqeuclidean") <= 1.
        agreement.append((hit.any(0).mean() + hit.any(1).mean()) / 2)
        close_pairs += int(hit.sum())
        pair_total += hit.size
    # At fixed XYZ and per-car counts, random vehicle labels have the pooled proximity rate.
    tri = np.triu_indices(len(subset), 1)
    pooled = (cdist(subset[:, :2], subset[:, :2], metric="sqeuclidean")[tri] <= 1).mean()
    d["near"] = float(np.mean(agreement))
    d["cross_excess"] = float(close_pairs / pair_total - pooled)
    return d


def frame_rows(ego, agents, index, weather, archive, regions, predicted, matches):
    from collect import iou_matrix
    from opencood.utils.box_utils import corner_to_center

    radar = [np.asarray(v) for v in ego["projected_radar"][0]]
    lidar = np.concatenate(ego["projected_lidar"][0])
    count = int(ego["record_len"].sum())
    ids, paths = map(list, zip(*agents))
    require(count == len(radar) == len(ids) == len(set(ids)) == len(set(paths)),
            f"Vehicle identity/source mismatch {weather}/{index}")
    require(sum(ego["ego_flag"][0]) == 1, "Unexpected ego flags")
    xyz = [p[:, :3].copy() for p in radar]
    xyz_combined = np.concatenate(xyz)
    identity = dict(cav_ids=ids, radar_paths=paths, points_per_cav=list(map(len, xyz)),
                    ego_slot=int(ego["ego_flag"][0].index(True)))
    shared = dict(weather=weather, index=index, scene=archive["key"][0],
                  timestamp=archive["key"][1], cav_total=count)
    gt_corners = [g["corners"] for g in archive["fixed"]]
    require(set(matches) == {str(g["object_id"]) for g in archive["fixed"]},
            f"Target identity mismatch {weather}/{index}")

    def measure(box):
        return point_stats(xyz, xyz_combined, box)

    rows, used = [], set()
    for j, obj in enumerate(archive["fixed"]):
        box = np.asarray(obj["box"], dtype=np.float32)
        oid = str(obj["object_id"])
        d = measure(box)
        lidar_n, coverage = point_stats(lidar, None, box)
        require((lidar_n, coverage, d["radar"]) == (regions[j, 0], regions[j, 1], regions[j, 9]),
                f"Fixed box cached point statistics differ {weather}/{index}/{oid}")
        m = matches[oid]["matched"]["0.7"]
        if m["R0"] is not None:
            require(m["R0"]["prediction"] not in used, "Duplicate matched prediction")
            used.add(m["R0"]["prediction"])
        rows.append(dict(**shared, **d, kind="target", id=oid, lidar=lidar_n, lidar_cells=coverage,
                         distance=float(regions[j, 16]), area=float(regions[j, 17]),
                         success=int(m["R0"] is not None), off_success=int(m["R1"] is not None)))
    corners = np.asarray(predicted["boxes"], dtype=np.float32).reshape(-1, 8, 3)
    require(len(corners) == len(predicted["scores"]) and used <= set(range(len(corners))),
            f"Prediction index mismatch {weather}/{index}")
    boxes = corner_to_center(corners, order="hwl")
    overlap = iou_matrix(corners, gt_corners)
    for k, (box, score) in enumerate(zip(boxes, predicted["scores"])):
        if not np.isfinite(box).all() or (box[3:6] <= 0).any():
            raise ValueError(f"Malformed saved prediction {weather}/{index}/{k}")
        d = measure(box)
        lidar_n, coverage = point_stats(lidar, None, box)
        iou = float(overlap[k].max()) if len(gt_corners) else 0.
        rows.append(dict(**shared, **d, kind="prediction", id=str(k), lidar=lidar_n,
                         lidar_cells=coverage, score=score, distance=float(np.linalg.norm(box[:2])),
                         area=float(box[4]*box[5]), success=int(k in used), max_iou=iou))
    return rows, identity


def collect(source, output, smoke, workers):
    import torch
    from torch.utils.data import DataLoader, Subset
    run = import_runtime()
    from checkpoint import seed

    marker = read(source / "COMPLETE.json")
    contract = digest(source / "CONTRACT.json")
    require(marker["status"] == "complete" and marker["contract"] == contract, "D2 contract differs")
    require(digest(F0/"config.yaml") == read(source/"CONTRACT.json")["inputs"][str(F0/"config.yaml")],
            "F0 loader config differs")
    for key in ("TARGET_ROWS.jsonl.gz", "TARGET_LEVEL_RESULTS.json", "RADAR_PAIRS.json"):
        require(digest(source/key) == marker["artifacts"][key], f"Frozen summary hash differs: {key}")
    labels = defaultdict(dict)
    with gzip.open(source/"TARGET_ROWS.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            key = (row["weather"], row["index"])
            require(row["object_id"] not in labels[key], f"Duplicate frozen target {key}")
            labels[key][row["object_id"]] = row
    pairing = {x["index"]: x for x in read(source/"RADAR_PAIRS.json")["rows"] if x["split"]=="validate"}
    require(set(pairing) == set(range(829)), "Missing archived Radar frame identities")
    for i, row in pairing.items():
        r = row["radar"]
        require(all(r[w]["projected"] == r["clean"]["projected"] for w in WEATHERS),
                f"Projected Radar changes across weather {i}")
    summaries = read(source/"TARGET_LEVEL_RESULTS.json")["weather"]
    print("VERIFIED_D2_INPUT_MANIFESTS", flush=True)
    for weather in WEATHERS:
        seed(SEED)
        ds, _ = run.build(F0/"config.yaml", condition=weather, visualize=True)
        require(len(ds) == 829 and ds.native.proj_first, "Unexpected F0 validation loader")
        collate = audit_tags(ds)
        indices = list(range(829)) if not smoke else [0, 42, 99, 157, 390, 564, 828]
        loader = DataLoader(Subset(ds, indices), batch_size=1, num_workers=workers,
                            collate_fn=collate, shuffle=False)
        part = output/f"{weather}.jsonl.gz"
        done = output/f"{weather}.json"
        identity = {"archive_contract": contract, "source_sha256": digest(Path(__file__)),
                    "smoke": smoke, "weather": weather, "frames": indices}
        if done.exists():
            require(read(done) == {**identity, "sha256": digest(part)}, "Resume identity differs")
            print("REUSED", weather, flush=True)
            continue
        tmp = part.with_suffix(".tmp.gz")
        total = Counter()
        with gzip.open(tmp, "wt", encoding="utf8") as f:
            for k, (i, batch) in enumerate(zip(indices, loader, strict=True), 1):
                obs, regions, h = cached(source/"validate"/weather/f"{i:04d}.npz", contract)
                d2, _, _ = cached(source/"D2"/weather/f"{i:04d}.npz", contract)
                require(obs["key"] == d2["key"] == pairing[i]["key"] == list(ds.keys[i])
                        and d2["observations"] == h, f"Observation and detection frame differ {i}")
                native = checked_radar(batch)
                require(native["projected"] == obs["radar"]["projected"] ==
                        pairing[i]["radar"][weather]["projected"],
                        f"Per-vehicle projected Radar hash differs {weather}/{i}")
                require(all(row["key"] == obs["key"] for row in labels[weather,i].values()),
                        f"D2 target frame identity differs {i}")
                rows, cars = frame_rows(batch["ego"], batch["audit_agents"], i, weather,
                                        obs, regions, d2["predictions"]["R0"], labels[weather,i])
                total.update((r["kind"], r["success"]) for r in rows)
                record = dict(index=i, key=obs["key"], cars=cars, projected=native["projected"],
                              reloaded_voxels_exact=native["voxel_points"] == obs["radar"]["voxel_points"],
                              rows=rows)
                f.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                if k % 50 == 0 or smoke:
                    print("FRAMES", weather, k, len(indices), flush=True)
        if not smoke:
            m = summaries[weather]["modalities"]["R0"]["F"]["0.7"]
            require(total == {("target",1):m["tp"], ("target",0):m["fn"],
                              ("prediction",1):m["tp"], ("prediction",0):m["fp"]},
                    f"Reused official frozen output totals differ: {weather}: {total}")
        tmp.replace(part)
        write(done, {**identity, "sha256": digest(part)})
        print("WEATHER_COMPLETE", weather, dict(total), flush=True)


def read_records(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8")
    temp.replace(path)


def group_stats(rows):
    labels = Counter(str(min(r["support"], 3)) for r in rows)
    return {k: {"n": labels[k], "fraction": labels[k]/len(rows) if rows else None}
            for k in ("0", "1", "2", "3")}


def diagnostics(rows, target):
    fields = BASE + (() if target else ("score",)) + MULTI + SPATIAL
    x = np.array([[r[k] for k in fields] for r in rows], dtype=float)
    y = np.array([r["success"] for r in rows])
    scenes = np.array([r["scene"] for r in rows])
    support = np.array([r["support"] for r in rows])
    lidar = np.array([r["lidar"] for r in rows])
    require(len(set(scenes)) == 6 and set(y) == {0,1}, "Missing test scenes or classes")
    base_n = len(fields) - len(MULTI) - len(SPATIAL)
    n = base_n + len(MULTI)
    preds = np.full((len(y), 3), np.nan)
    for s in sorted(set(scenes)):
        fit, test = scenes != s, scenes == s
        base = np.log1p(x[:, :base_n])
        poly = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False))
        lift = np.zeros((len(y), base_n + (base_n*(base_n+1))//2))
        lift[fit] = poly.fit_transform(base[fit])
        lift[test] = poly.transform(base[test])
        for j, stop in enumerate((base_n, n, len(fields))):
            z = np.column_stack([lift, x[:, base_n:stop]])
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1))
            clf.fit(z[fit], y[fit])
            require(clf.steps[-1][1].n_iter_[0] < 1000, f"Logistic fit not converged {s}/{j}")
            preds[test,j] = clf.predict_proba(z[test])[:,1]
    require(np.isfinite(preds).all(), "Missing held-out probabilities")
    outputs = {}
    for name, select in (("all",np.ones(len(y),bool)), ("multi",support>=2),
                         ("lidar_zero",lidar==0), ("radar_seen",support>0),
                         ("1-5_lidar",(lidar>0)&(lidar<=5)),
                         ("strict_fp_control",np.array([r.get("max_iou",0.)<.3 or bool(r["success"])
                                                        for r in rows], dtype=bool))):
        if target and name=="strict_fp_control":
            continue
        def measures(mask, j):
            t,p = y[mask],preds[mask,j]
            if not len(t) or len(np.unique(t))<2:
                return None
            return dict(auc=roc_auc_score(t,p), ap=average_precision_score(t,p),
                        logloss=log_loss(t,p,labels=[0,1]))

        pooled = {k:measures(select,j) for j,k in enumerate("ABC")}
        scene_metrics = {str(s): {k:measures(select&(scenes==s),j) for j,k in enumerate("ABC")}
                         for s in sorted(set(scenes))}
        paired = {}
        rng = np.random.default_rng(SEED)
        for first,last in ("AB","BC","AC"):
            vals = np.asarray([m[last]["auc"]-m[first]["auc"] for m in scene_metrics.values()
                               if m[first] is not None and m[last] is not None])
            paired[f"{last}-{first}"] = dict(
                pooled_auc_delta=None if pooled[first] is None else pooled[last]["auc"]-pooled[first]["auc"],
                mean_scene_delta=float(vals.mean()) if len(vals) else None,
                interval=np.quantile(rng.choice(vals,size=(3000,len(vals)),replace=True).mean(1),
                                     [.025,.975]).tolist() if len(vals)>=4 else None,
                n_scenes=len(vals))
        outputs[name] = dict(n=int(select.sum()), positive=int(y[select].sum()),
                             pooled=pooled, scene_metrics=scene_metrics, contrasts=paired)
    return outputs, preds


def f(value):
    return "—" if value is None else f"{value:.4f}"


def summarize(out, smoke, observations=None):
    observations = out if observations is None else observations
    prior = read(observations/"COMPLETE.json") if observations != out else None
    result = {}
    evidence = {}
    for w in WEATHERS:
        path = observations/f"{w}.jsonl.gz"
        manifest = observations/f"{w}.json"
        if prior is not None:
            require(digest(path) == prior[path.name] and digest(manifest) == prior[manifest.name],
                    f"Completed observations hash differs: {w}")
        meta = read(manifest)
        require(meta["smoke"] == smoke, f"Smoke/formal observation mismatch: {w}")
        require(meta["sha256"] == digest(path), f"Collected geometry hash differs: {w}")
        frames = read_records(path)
        require([x["index"] for x in frames] == meta["frames"], "Frame cache index mismatch")
        rows = [r for x in frames for r in x["rows"]]
        gt = [r for r in rows if r["kind"]=="target"]
        pred = [r for r in rows if r["kind"]=="prediction"]
        zero = [r for r in gt if r["lidar"]==0]
        evidence[w] = [(x["key"], x["cars"], x["projected"]) for x in frames]
        result[w] = dict(frames=len(frames), scenes=len({r["scene"] for r in gt}),
                         exact_voxel_reloads=sum(x["reloaded_voxels_exact"] for x in frames),
                         support_target=group_stats(gt), support_lidar_zero=group_stats(zero),
                         available_agents=dict(Counter(str(len(x["cars"]["cav_ids"])) for x in frames)),
                         duplicate_nonempty_projected=sum(
                             len([h for h,n in zip(x["projected"],x["cars"]["points_per_cav"]) if n])
                             != len({h for h,n in zip(x["projected"],x["cars"]["points_per_cav"]) if n})
                             for x in frames),
                         target_rows=len(gt), prediction_rows=len(pred))
        gr = {"all": (gt,pred), "lidar_zero":(zero,[r for r in pred if r["lidar"]==0])}
        result[w]["counts"] = {}
        for name,(a,b) in gr.items():
            result[w]["counts"][name] = {}
            for support in ("0","1","2","3"):
                aa=[r for r in a if str(min(r["support"],3))==support]
                bb=[r for r in b if str(min(r["support"],3))==support]
                result[w]["counts"][name][support] = dict(
                    target_n=len(aa), target_hit=sum(r["success"] for r in aa),
                    help=sum(r["success"] and not r["off_success"] for r in aa),
                    harm=sum(r["off_success"] and not r["success"] for r in aa),
                    pred_n=len(bb), fp=sum(not r["success"] for r in bb),
                    spatial_hit=sum(r["near"]>0 for r in aa),
                    pred_spacing_fp=sum(r["near"]>0 and not r["success"] for r in bb))
        result[w]["spatial_positive_summary"] = {}
        for k,arr in (("pred_tp",[r for r in pred if r["success"]]),
                      ("pred_fp",[r for r in pred if not r["success"]]),
                      ("target_hit",[r for r in gt if r["success"]]),
                      ("target_miss",[r for r in gt if not r["success"]])):
            arr = [r for r in arr if r["support"]>=2]
            result[w]["spatial_positive_summary"][k] = dict(
                n=len(arr), near_1m=sum(r["near"]>0 for r in arr),
                same_cell_04=sum(r["share04"]>0 for r in arr),
                same_cell_08=sum(r["share08"]>0 for r in arr),
                mean_cross_excess=float(np.mean([r["cross_excess"] for r in arr])) if arr else None)
        if not smoke:
            oof_file = out/f"{w}_held_out.jsonl.gz"
            with gzip.open(oof_file, "wt", encoding="utf8") as f_out:
                for name, data in (("target_success",gt),("prediction_correct",pred)):
                    metric, preds = diagnostics(data, name=="target_success")
                    result[w][name] = metric
                    for r,p in zip(data,preds):
                        o = {k:r[k] for k in ("scene","timestamp","kind","id","success","support","lidar")}
                        o["probability"] = dict(zip("ABC", p.tolist()))
                        f_out.write(json.dumps(o, separators=(",", ":"))+"\n")
    require(evidence["fog"] == evidence["snow"], "Vehicle identity and frame geometry across weather differ")
    write(out/"RESULTS.json", result)
    if prior is not None:
        write(out/"INPUTS.json", dict(observations=str(observations),
              source_completion_sha256=digest(observations/"COMPLETE.json"),
              source_files={p:prior[p] for w in WEATHERS for p in (f"{w}.jsonl.gz",f"{w}.json")},
              analysis_sha256=digest(Path(__file__))))
    lines = ["# 冻结 F0 的多车雷达观测诊断","",
             "每个统计单位是某个协作帧中的一个固定晴天真值，重复出现的车辆按帧计。"
             "每车在参考框内至少有一个真实投影雷达点即记一次观测。"
             "两辆车的雷达点在水平面 1 米内有配对，记为空间相近。另以 0.4 和 0.8 米网格检查同格。"
             "空间距离用 XYZ 坐标中的 XY 计算，未使用第四通道。","",
             "| 天气 / 范围 | 0辆 | 1辆 | 2辆 | ≥3辆 |","|---|---:|---:|---:|---:|"]
    for w,v in result.items():
        for key,t in (("support_target","全部固定真值"),("support_lidar_zero","LiDAR 无点")):
            data=v[key]
            cells=[f"{d['n']} ({100*d['fraction']:.2f}%)" if d["fraction"] is not None else "0"
                   for d in data.values()]
            lines.append(f"| {w} / {t} | "+" | ".join(cells)+" |")
    lines += ["","## 检出、漏检和误检","",
              "目标命中和预测框误检来自 D2 已有固定真值评测，框重叠阈值为 0.7。"
              "每项用逐场景留出的统计判别器比较。A 控制 LiDAR 点数及覆盖、距离、框面积、"
              "雷达总点数和总覆盖、现场车辆数，预测框另控制原检测分数。"
              "B 加入独立来源数量和最强单车点数。C 再加入跨车点距离、同格以及固定点数后的邻近比例差。","",
              "| 天气 / 任务 / 分组 | 样本 / 正例 | A / B / C 的 AUC | B−A 场景均值及区间 | C−B 场景均值及区间 |",
              "|---|---:|---|---|---|"]
    for w,v in result.items():
        for name in ("target_success","prediction_correct"):
            if name not in v:
                continue
            for group in ("all","multi","lidar_zero","strict_fp_control"):
                if group not in v[name]:
                    continue
                s=v[name][group]
                values=" / ".join(f(d["auc"] if d else None) for d in s["pooled"].values())
                effects=[]
                for key in ("B-A","C-B"):
                    h=s["contrasts"][key]
                    ci = "" if h["interval"] is None else " ["+", ".join(f(a) for a in h["interval"])+"]"
                    effects.append(f(h["mean_scene_delta"])+ci+f" ({h['n_scenes']}场景)")
                lines.append(f"| {w} / {name} / {group} | {s['n']} / {s['positive']} | {values} | "
                             + " | ".join(effects)+" |")
    lines += ["","AUC 越高表示排序区分越好。区间对有效场景等权重采样。"
              "预测框由 F0 产生，关联检验可能受候选筛选和漏标影响。"
              "本实验没有干预在线融合，无法单独证明跨车一致性可以减少误检，也无法判定 F0 已经充分利用。",""]
    (out/"RESULTS.md").write_text("\n".join(lines),encoding="utf8")
    files = ["RESULTS.json","RESULTS.md"]
    if prior is not None:
        files.append("INPUTS.json")
    else:
        files.extend(f"{w}{suffix}" for w in WEATHERS for suffix in (".json",".jsonl.gz"))
    if not smoke:
        files.extend(f"{w}_held_out.jsonl.gz" for w in WEATHERS)
    write(out/"COMPLETE.json",{p:digest(out/p) for p in files})
    print("COMPLETE_MULTICAR_RADAR", flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--verified-observations", type=Path,
                   help="Recompute statistics from a completed collection without reloading point clouds")
    a=p.parse_args()
    require(not a.out.resolve().is_relative_to(SOURCE.resolve()), "Independent output directory required")
    a.out.mkdir(parents=True,exist_ok=True)
    require(not (a.out/"COMPLETE.json").exists(),"Result already completed")
    if a.verified_observations is None:
        collect(SOURCE,a.out,a.smoke,a.workers)
    else:
        require(not a.out.resolve().is_relative_to(a.verified_observations.resolve()),
                "Independent analysis directory required")
    summarize(a.out,a.smoke,a.verified_observations)


if __name__=="__main__":
    main()

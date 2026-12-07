"""Bind M0, M1 and R4 to the sealed sixth-epoch weight and actual archived frames."""
from pathlib import Path

from gspr_center_reconstruction_attribution.common import source_id as attribution_source
from gspr_center_reconstruction_mechanism_c.common import source_id as c14_source
from gspr_center_reconstruction_r0r3.common import source_id as r03_source
from gspr_joint_degradation_diagnostics.common import checked_complete
from gspr_observation_guided_center_reconstruction.common import source_id as m03_source

from .common import (
    HERE,
    bound,
    checked,
    digest,
    identity,
    protect,
    read,
    require,
    seal,
    shards,
    source_id,
    write,
)


def historic(root, variant, contract, source, frames, fixed, attr_index=None):
    train = root / "train" / variant
    complete = checked(train)
    expected = dict(source=source, setup=identity(contract), variant=variant, stage="train")
    if not complete or read(train / "CONTRACT.json")["request"] != expected:
        raise ValueError(f"Invalid historical training contract: {train}")
    epoch = train / "epochs/06/EPOCH.json"
    checkpoint = epoch.with_name("weights.pth")
    record = read(epoch)
    sha = record["hashes"]["weights.pth"]
    if (
        record["epoch"] != 6
        or record["counts"]["steps"] != 1010
        or complete["outputs"].get("epochs/06/weights.pth") != sha
    ):
        raise ValueError(f"Invalid historical sixth epoch: {train}")
    require(checkpoint, sha)
    scopes = {}
    for name, count, gt in (("pilot6", 180, 1200), ("full6", 829, 6224)):
        folder = root / "evaluation" / variant / name
        done = checked_complete(folder)
        run = read(folder / "CONTRACT.json")
        req = run["request"]
        idx = read(folder / "RESULT_INDEX.json")
        if (
            req["code"] != source
            or req["setup"] != identity(contract)
            or req["variant"] != variant
            or req["epoch"] != 6
            or req["weight"] != sha
            or req["fixed"] != fixed
            or len(req["frames"]) != count
            or len({tuple(x) for x in req["frames"]}) != count
            or list(idx) != [f"{i:04}.json" for i in range(1, count + 1)]
            or req["scope"] != (name if attr_index else name[:-1])
            or (name == "pilot6" and req["frames"] != frames)
        ):
            raise ValueError(f"Historical evaluation identity differs: {folder}")
        index_sha = done["outputs"]["RESULT_INDEX.json"]
        if (
            attr_index
            and attr_index["receipt_indexes"].get(f"evaluation/{variant}/{name}/RESULT_INDEX.json") != index_sha
        ):
            raise ValueError(f"Attribution report does not bind the R4 receipt index: {folder}")
        scopes[name] = dict(path=str(folder), index=index_sha, contract=run["id"], frames=req["frames"], gt=gt)
    return dict(path=str(checkpoint), weight=sha, source=source, scopes=scopes, epoch=digest(epoch))


def run(root, m03, attr, resume):
    cfg = read(HERE / "config.json")
    for name, get in (
        ("m03_source", m03_source),
        ("c14_source", c14_source),
        ("r03_source", r03_source),
        ("attribution_source", attribution_source),
    ):
        if get() != cfg[name]:
            raise ValueError(f"Deploy the pinned historical source: {name}")
    if not checked(m03 / "preflight") or not checked(attr / "preflight") or not checked(m03 / "historical"):
        raise ValueError("A sealed historical preflight is missing")
    a = read(attr / "preflight/RUN_CONTRACT.json")
    m = read(m03 / "preflight/RUN_CONTRACT.json")
    h = read(m03 / "historical/PREFLIGHT.json")
    index = read(attr / "REPORT_INDEX.json")
    if (
        a["source"] != cfg["attribution_source"]
        or a["history"] != h
        or a["base_run"] != identity(m)
        or m["history"] != identity(h)
        or m["source"] != cfg["m03_source"]
        or index["contract"] != identity(a)
        or index["source"] != a["source"]
        or a["runtime"] != m["runtime"]
    ):
        raise ValueError("Historical M0/M1/R4 contracts disagree")
    require(attr / "CHECKPOINT_IDENTITY.json", index["outputs"]["CHECKPOINT_IDENTITY.json"])
    model_cfg = m["config"]
    r4_cfg = a["config"]
    grid = dict(height=100, width=352, stride=2, origin_xy=[-140.8, -40.0], step_xy=[0.8, 0.8], offset_m=3.0)
    if any(model_cfg[k] != v or r4_cfg[k] != v for k, v in grid.items()):
        raise ValueError("Historical first-scale grid is not the expected V2X-R grid")
    if type(r4_cfg.get("geometry_seed_offset")) is not int:
        raise ValueError("Historical R4 contract lacks an integer geometry_seed_offset")
    protect(root, [*map(Path, h["paths"].values()), Path(h["s1"]), Path(h["train"])])
    hist = {
        g: historic(loc, g, ct, ct["source"], h["frames"], h["fixed"], bind)
        for g, loc, ct, bind in (("M0", m03, m, None), ("M1", m03, m, None), ("R4", attr, a, index))
    }
    if {g: r["weight"] for g, r in hist.items()} != cfg["checkpoint_epoch6"]:
        raise ValueError("Sixth-epoch weights differ from the locally audited historical receipts")
    if index["weights"]["R4"]["epoch6"]["sha"] != hist["R4"]["weight"]:
        raise ValueError("Archived R4 weight disagrees with its report index")
    frames = hist["M1"]["scopes"]["full6"]["frames"]
    if (
        any(ref["scopes"]["full6"]["frames"] != frames for ref in hist.values())
        or len({x[0] for x in frames}) != 6
    ):
        raise ValueError("M0/M1/R4 do not share the historical six-scene frame order")
    if not set(map(tuple, h["frames"])).issubset(map(tuple, frames)):
        raise ValueError("Historical Pilot is not contained in full validation")
    source = source_id()
    shared = dict(
        source=source,
        experiment=cfg,
        config=model_cfg,
        r4_config=r4_cfg,
        history=h,
        runtime=m["runtime"],
        refs=hist,
        frames=frames,
        pilot=h["frames"],
        shards=shards(frames),
        historical_contracts={"M03": identity(m), "attribution": identity(a)},
    )
    folder = root / "preflight"
    cid = bound(folder, shared, resume)
    values = {
        "RUN_CONTRACT.json": shared,
        "SOURCE_SHA256.json": read(HERE / "SOURCE_SHA256.json"),
        "CHECKPOINT_IDENTITY.json": {
            k: {n: x[n] for n in ("path", "weight", "source", "epoch")} for k, x in hist.items()
        },
        "FRAME_MANIFEST.json": dict(
            full=frames, pilot=h["frames"], truth={"full": 6224, "pilot": 1200}, fixed=h["fixed"]
        ),
        "SHARD_MANIFEST.json": {
            k: dict(positions=p, frames=[frames[i] for i in p]) for k, p in shared["shards"].items()
        },
    }
    if not checked(folder):
        for name, value in values.items():
            write(folder / name, value)
            write(root / name, value)
        seal(folder, cid, values)
    print(
        f"PASS preflight: M0, M1 and R4 epoch 6; H2 shard sizes {[len(x) for x in shared['shards'].values()]}",
        flush=True,
    )

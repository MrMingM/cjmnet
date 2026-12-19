"""Verify the Formal20 Q0 audit and export its summary without reading model weights."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "v2xr_formal20_evidential_q0"
POLICIES = ("F", "F_global", "O", "O*")
LEVELS = ("0.3", "0.5", "0.7")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def recompute_verdict(results, expected_patch):
    # The ordinary Git checkout does not include all historical imports.
    bundle = PACKAGE / "formal20_q0_source.tar.gz"
    checksum = bundle.with_name(bundle.name + ".sha256").read_text(encoding="ascii").split()[0]
    require(sha256(bundle.read_bytes()).hexdigest() == checksum, "Corrected deploy archive differs")
    code = (
        "import json, sys\n"
        "from v2xr_formal20_evidential_q0.contract import source_id\n"
        "from v2xr_formal20_evidential_q0.report import decide\n"
        "source_id()\n"
        "print(json.dumps(decide(json.load(sys.stdin))))\n"
    )
    with TemporaryDirectory() as folder:
        with tarfile.open(bundle, "r:gz") as archive:
            report = archive.extractfile(f"formal20_q0_source/{PACKAGE.name}/report.py").read()
            require(sha256(report).hexdigest() == expected_patch, "Bundled report differs from recovery patch")
            archive.extractall(folder, filter="data")
        run = subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(folder) / "formal20_q0_source",
                             input=results, stdout=subprocess.PIPE, check=True)
    return json.loads(run.stdout)


def read_archive(path):
    files = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            require(member.isfile() and not name.is_absolute() and ".." not in name.parts
                    and str(name) not in files, f"Unexpected archive member: {member.name}")
            files[str(name)] = archive.extractfile(member).read()
    return files


def analyze(audit_path, deployed_path):
    files = read_archive(audit_path)

    def receipt(path):
        return json.loads(files[path])

    manifest_bytes = files["source/SOURCE_SHA256.json"]
    manifest = json.loads(manifest_bytes)
    protocol = receipt("source/q0_protocol.json")
    source = identity(manifest)
    index = "v2xr_formal20_evidential_q0/SOURCE_SHA256.json"
    deployed = read_archive(deployed_path)
    sealed = manifest["files"] | manifest["dependencies"]
    require(set(deployed) == {f"formal20_q0_source/{name}" for name in (*sealed, index)}
            and deployed[f"formal20_q0_source/{index}"] == manifest_bytes,
            "Deployed source manifest or inventory differs")
    for name, expected in sealed.items():
        actual = sha256(deployed[f"formal20_q0_source/{name}"].replace(b"\r\n", b"\n")).hexdigest()
        require(actual == expected, f"Deployed source differs: {name}")

    inputs, complete = (receipt(f"{name}.json") for name in ("INPUT", "COMPLETE"))
    recovery = receipt("REPORT_RECOVERY.json")
    patch = PACKAGE / "report.py"
    patch_sha = sha256(patch.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    require(inputs["status"] == "VERIFIED" and inputs["source"] == recovery["source"] == source
            and patch_sha == recovery["report_patch_sha256"], "Source or recovery identity differs")
    input_sha = identity(inputs)
    groups = [f"{seed}/{weather}" for seed in protocol["seeds"] for weather in protocol["weathers"]]

    parity_by_phase = {}
    for phase, frame_count in (("pilot", protocol["pilot_per_weather"]), ("full", protocol["frames"])):
        parity = receipt(f"PARITY_{phase.upper()}.json")
        folder = f"replay/{phase}/"
        artifacts = parity["artifacts"]
        require(parity["status"] == "PASS" and parity["all_native_AP_compared"] == (phase == "full")
                and parity["frames"] == frame_count * len(groups) and parity["input"] == input_sha
                and parity["groups"] == groups and set(artifacts) ==
                {name.removeprefix(folder) for name in files if name.startswith(folder)},
                f"Invalid {phase} parity receipt")
        for name, expected in artifacts.items():
            require(sha256(files[folder + name]).hexdigest() == expected, f"Replay file differs: {phase}/{name}")
        parity_by_phase[phase] = parity

    parity_sha = sha256(files["PARITY_FULL.json"]).hexdigest()
    require(complete == dict(status="COMPLETE", input=input_sha, parity_sha=parity_sha,
                             frames=parity_by_phase["full"]["frames"]), "Invalid completion receipt")
    overnight = receipt("OVERNIGHT_STATUS.json")
    results = receipt("replay/full/RESULTS.json")
    require(set(results) == set(groups), "Unexpected full results groups")
    verdicts, checks, r4 = recompute_verdict(files["replay/full/RESULTS.json"], patch_sha)
    require(receipt("VERDICT.json") == dict(status="COMPLETE", verdicts=verdicts, checks=checks,
                                          r4=r4, input=input_sha, parity=parity_sha)
            and overnight["status"] == "COMPLETE" and overnight["verdicts"] == verdicts,
            "Recomputed verdict differs")

    cohort = {}
    for group, row in results.items():
        baseline = row["scores"]["R0"]
        require(set(baseline["policies"]) == set(POLICIES) and row["frames"] == protocol["frames"]
                and all(set(levels) == set(LEVELS)
                        for levels in baseline["policies"].values())
                and len(row["scenes"]["R0"]) == 6, f"Unexpected frame or metric roster: {group}")
        for policy in ("F", "F_global"):
            require(all(baseline["policies"][policy][level]["gt"] == protocol["fixed_gt"]
                        for level in LEVELS), f"Fixed ground truth differs: {group}/{policy}")
        transitions = receipt(f"replay/full/{group.replace('/', '-')}-transitions.json")
        require([frame["index"] for frame in transitions] == list(range(row["frames"])),
                f"Frame roster differs: {group}")
        rank = Counter()
        for frame in transitions:
            fixed, native = (frame["arms"][arm] for arm in ("R3_fixedK", "R3_nativeK"))
            rank["different_selected_order"] += fixed["selected_anchors"] != native["selected_anchors"]
            old, new = set(fixed["fp_before"]), set(fixed["fp_after"])
            rank.update(found=len(fixed["found"]), lost=len(fixed["lost"]),
                        fp_added=len(new - old), fp_removed=len(old - new))
        transition = row["scores"]["R3_fixedK"]["transition"]
        require(rank["found"] == transition["found"] and rank["lost"] == transition["lost"]
                and rank["fp_added"] - rank["fp_removed"] == transition["fp_after"] - transition["fp_before"],
                f"Frame transitions differ from group totals: {group}")
        cohort[group] = dict(transition, **rank)

    stage_bytes = files["replay/full/STAGE_COUNTS.csv"]
    stages = list(csv.DictReader(StringIO(stage_bytes.decode("utf-8"))))
    require(Counter(f"{row['seed']}/{row['weather']}" for row in stages) ==
            {group: protocol["frames"] for group in groups}, "Stage frame counts differ")
    return dict(audit_archive_sha256=sha256(audit_path.read_bytes()).hexdigest(),
                deployed_archive_sha256=sha256(deployed_path.read_bytes()).hexdigest(),
                deployed_source=source, deployed_file_count=len(sealed), report_patch_sha256=patch_sha,
                completed_at=overnight["at"], previous_report_error=recovery["prior_status"]["error"],
                input_sha256=input_sha, history_sha256=inputs["history_sha"],
                model_receipts={seed: {key: value for key, value in details.items()
                                      if key.endswith("_sha") or key in ("task", "runtime_source")}
                                for seed, details in inputs["seeds"].items()},
                completion=complete, parity=parity_by_phase, verdicts=verdicts, checks=checks, r4=r4,
                r3_transitions=cohort, topk_limited_frames=sum(int(row["K"]) < int(row["V"]) for row in stages),
                max_valid_candidates=max(int(row["V"]) for row in stages),
                timings=receipt("replay/full/TIMINGS.json")), files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("deployed_source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary, files = analyze(args.audit, args.deployed_source)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "Q0_AUDIT.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                               encoding="utf-8", newline="\n")
    for name in ("AP_MATRIX.csv", "RESULTS.json"):
        (args.output / name).write_bytes(files[f"replay/full/{name}"])
    print(f"Verified {summary['completion']['frames']} frames and {summary['deployed_file_count']} source files. "
          f"Verdict: {', '.join(summary['verdicts'])}")


if __name__ == "__main__":
    main()

"""Build the LF-only deployment ZIP on the development machine. Runtime never regenerates pins."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUFFIX = {".json", ".md", ".py", ".sh"}
# Dynamic imports in the frozen runtime prepend these directories to sys.path.
BARE = {
    "observe": "v2xr_official_repro/observe.py",
    "common": "v2xr_official_repro/common.py",
    "checkpoint": "gspr_repe/checkpoint.py",
    "models": "gspr_repe/models.py",
    "modules": "gspr_repe/modules.py",
    "auditlib": "gspr_repe/auditlib.py",
    "support": "v2xr_protocol_audit/support.py",
    "predict": "v2xr_protocol_audit/predict.py",
    "evaluate": "v2xr_protocol_audit/evaluate.py",
    "train_acceptance": "gspr_repe/train_acceptance.py",
    "geometry_warnings": "v2xr_fusion_pot/parallel/geometry_warnings.py",
    "e01_common": "gspr_e01/e01_common.py",
    "adapters": "gspr_e01/adapters.py",
}
DATA = (
    "v2xr_official_repro/UPSTREAM.json",
    "v2xr_protocol_audit/EVIDENCE.json",
    "gspr_context_propagation_a7/config.json",
    "gspr_stage2_supervision_validation/config.json",
    "gspr_joint_degradation_diagnostics/config.json",
    "gspr_e01/settings.json",
    "gspr_repe/settings.json",
    "v2xr_gspr_clean/settings.json",
    "v2xr_gspr_clean/PINS.json",
    "gspr_repe/PINS.json",
    "v2xr_train_attfuse/TRAIN_DATA_ACCEPTANCE.json",
)
DYNAMIC = (
    "v2xr_train_attfuse/auditlib.py",
    "v2xr_train_attfuse/train_acceptance.py",
    "v2xr_gspr_clean/integration.py",
    "attfuse_gspr/reliability.py",
    *BARE.values(),
)


def normalized(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def dependencies(own):
    """Resolve project imports; the installed OpenCOOD runtime has its own authenticated upstream inventory."""
    todo = list(own) + [ROOT / v for v in (*DYNAMIC, *DATA)]
    seen = set()

    def resolve(base):
        for candidate in (base.with_suffix(".py"), base / "__init__.py"):
            if candidate.is_file() and candidate not in seen:
                todo.append(candidate)

    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        if path.suffix != ".py":
            continue
        for parent in path.relative_to(ROOT).parents:
            init = ROOT / parent / "__init__.py"
            if parent != Path(".") and init.exists() and init not in seen:
                todo.append(init)
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(n, ast.ImportFrom):
                names = [n.module or ""]
                if n.level:
                    scope = path.parents[n.level - 1]
                    base = scope.joinpath(*(n.module or "").split("."))
                    resolve(base)
                    for attr in n.names:
                        if attr.name != "*":
                            resolve(base / attr.name)
                    continue
            elif isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            else:
                continue
            for name in names:
                first = name.split(".")[0]
                if name in BARE:
                    todo.append(ROOT / BARE[name])
                elif first != "opencood" and (ROOT / first).is_dir() and first not in ("tests", "models"):
                    base = ROOT.joinpath(*name.split("."))
                    resolve(base)
                    if isinstance(n, ast.ImportFrom):
                        for a in n.names:
                            if a.name != "*":
                                resolve(base / a.name)
    return sorted(seen - set(own))


def build():
    own = sorted(
        p for p in HERE.rglob("*") if p.is_file() and p.suffix in SUFFIX and p.name != "SOURCE_SHA256.json"
    )
    frozen = dependencies(own)

    def hashes(files):
        return {p.relative_to(ROOT).as_posix(): sha256(normalized(p)).hexdigest() for p in files}

    manifest = HERE / "SOURCE_SHA256.json"
    manifest.write_text(
        json.dumps(dict(files=hashes(own), dependencies=hashes(frozen)), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    members = sorted([*own, manifest])
    archive = ROOT / (HERE.name + ".zip")
    with zipfile.ZipFile(archive, "w") as z:
        for p in members:
            member = zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), date_time=(2026, 12, 3, 0, 0, 0))
            member.compress_type = zipfile.ZIP_DEFLATED
            member.external_attr = (0o100755 if p.suffix == ".sh" else 0o100644) << 16
            z.writestr(member, normalized(p))
    with zipfile.ZipFile(archive) as z:
        for p in members:
            if z.read(p.relative_to(ROOT).as_posix()) != normalized(p):
                raise ValueError(f"Archive member differs: {p}")
        if len(z.infolist()) != len(members) or z.testzip() is not None:
            raise ValueError("Archive integrity failed")
    checksum = sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_text(
        checksum + "  " + archive.name + "\n", encoding="ascii", newline="\n"
    )
    listing = archive.with_suffix(".files.txt")
    listing.write_text(
        "".join(f"{sha}  {name}\n" for name, sha in hashes(members).items()), encoding="utf-8", newline="\n"
    )
    print(
        f"{archive.name}: {len(members)} files, {len(frozen)} existing dependency hashes, SHA256 {checksum}"
    )


if __name__ == "__main__":
    build()

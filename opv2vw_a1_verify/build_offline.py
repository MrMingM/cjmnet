"""Build the reviewed local Python import closure and verify ZIP extraction."""
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from opv2vw_a1_verify.kit import CFG, HERE, ROOT, fingerprint, hash_file, read


def dependencies():
    names = (
        "attfuse_gspr.point_pillar_gspr_attfuse", "attfuse_gspr.loss",
        "opv2v_gspr_a1.opv2v_adapter", "opv2v_gspr_a1.aggregation",
        "opv2v_a1_mixed.data", "gspr_ggca.modules", "gspr_ggca.bridge", "gspr_repe.modules",
        "opencood.utils.eval_utils", "opencood.hypes_yaml.yaml_utils")
    files = set()
    pending = list(names)
    while pending:
        name = pending.pop()
        components = name.split(".")
        for size in range(1, len(components) + 1):
            base = ROOT.joinpath(*components[:size])
            package = base / "__init__.py"
            module = base.with_suffix(".py")
            if size != len(components):
                if package.is_file():
                    pending.append(".".join(components[:size]))
                continue
            path = package if package.is_file() else module
            if not path.is_file() or path in files:
                continue
            files.add(path)
            relative_context = name if path == package else name.rpartition(".")[0]
            for node in ast.walk(ast.parse(path.read_bytes(), str(path), feature_version=(3, 10))):
                if isinstance(node, ast.Import):
                    pending.extend(item.name for item in node.names)
                elif isinstance(node, ast.ImportFrom):
                    prefix = node.module or ""
                    if node.level:
                        prefix = importlib.util.resolve_name("." * node.level + prefix, relative_context)
                    pending.append(prefix)
                    pending.extend(prefix + "." + item.name for item in node.names if item.name != "*")
    return files


def build(output):
    ggca = ROOT / "gspr_ggca"
    approved = read(ggca / "source_snapshot.json")["files"]
    for name in ("modules.py", "settings.json", "bridge.py"):
        if hash_file(ggca / name) != approved[name]:
            raise ValueError(f"A1 source no longer matches the V2X-R A1 snapshot: {name}")
    if hash_file(ROOT / "opencood/utils/box_overlaps.pyx") != CFG["native_pyx_sha256"]:
        raise ValueError("Native extension source does not match the declared ABI source")
    files = dependencies() | {ggca / "settings.json", ggca / "source_snapshot.json"}
    files.update(p for p in HERE.rglob("*") if p.is_file()
                 and p.suffix in (".py", ".json", ".sh", ".md") and "__pycache__" not in p.parts)
    manifest = {p.relative_to(ROOT).as_posix(): hash_file(p) for p in sorted(files)}
    manifest_name = "OPV2VW_A1_SHA256.json"
    with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=9) as zip_out:
        for name in sorted(manifest):
            content = (ROOT / name).read_bytes()
            if name.endswith(".sh") and b"\r" in content:
                raise ValueError(f"Non-LF shell script: {name}")
            zip_out.writestr(name, content)
        zip_out.writestr(manifest_name, json.dumps(dict(files=manifest, identity=fingerprint(manifest)), indent=2) + "\n")
    with tempfile.TemporaryDirectory(prefix="opv2vw-a1-") as tmp:
        path = Path(tmp)
        with ZipFile(output) as zip_in:
            if zip_in.testzip() or set(zip_in.namelist()) != {*manifest, manifest_name}:
                raise ValueError("Archive file coverage or CRC differs")
            zip_in.extractall(path)
        for name, digest in manifest.items():
            extracted = path / name
            if hash_file(extracted) != digest:
                raise ValueError(f"Extracted bytes differ: {name}")
            if name.endswith(".py"):
                ast.parse(extracted.read_bytes(), name, feature_version=(3, 10))
        subprocess.run([sys.executable, "-B", "-c",
                        "from opv2vw_a1_verify.kit import verify_package; print(verify_package())"], cwd=path, check=True)
        subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s",
                        "opv2vw_a1_verify/tests", "-v"], cwd=path, check=True)
    print(f"{output}\n{len(manifest)} source files\n{output.stat().st_size} bytes\nSHA256={hash_file(output)}")


if __name__ == "__main__":
    build(ROOT / "opv2vw_a1_verify_offline.zip")

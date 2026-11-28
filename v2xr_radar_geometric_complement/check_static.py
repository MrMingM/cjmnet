"""Syntax/LF/package-hash validation only. Does not import scientific libraries."""
import argparse
import ast
import hashlib
import json
from pathlib import Path


def check_snapshot(snapshot):
    manifest = json.loads((snapshot / "MANIFEST.json").read_text(encoding="utf-8"))
    for path in snapshot.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_bytes(), filename=str(path))
        bridge_load_names = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "bridge"
            for alias in node.names
            if alias.name == "load"
        }
        for call in ast.walk(tree):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id in bridge_load_names):
                continue
            dependency = call.args[1] if len(call.args) > 1 else None
            if not (isinstance(dependency, ast.Constant)
                    and isinstance(dependency.value, str)):
                raise ValueError(f"Cannot check frozen dependency in {path}:{call.lineno}")
            if dependency.value not in manifest:
                raise ValueError(f"Unlisted frozen dependency {dependency.value} in {path}:{call.lineno}")

    for name, entry in manifest.items():
        path = snapshot / name
        if not path.resolve().is_relative_to(snapshot.resolve()) or not path.is_file():
            raise ValueError(f"Missing or invalid frozen snapshot file {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Frozen snapshot hash mismatch {name}")


def check(folder):
    files=[p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts
           and p.suffix in (".py",".sh",".md",".json")]
    for p in files:
        data=p.read_bytes()
        if b"\r" in data or not data.endswith(b"\n"):
            raise ValueError(f"Non-LF or missing final newline {p}")
        if p.suffix==".py":
            ast.parse(data,filename=str(p))
            compile(data,str(p),"exec")
        if p.suffix==".sh":
            for text in ("pipefail","[[","]]"):
                if text in data.decode():
                    raise ValueError(f"Forbidden shell construct {p}: {text}")
    check_snapshot(folder / "support_snapshot")
    manifest=folder/"DELIVERY_MANIFEST.json"
    if manifest.exists():
        for name,h in json.loads(manifest.read_text())["files"].items():
            p=folder/name
            if p.resolve().is_relative_to(folder.resolve()) is False:
                raise ValueError("Unsafe manifest filename")
            if hashlib.sha256(p.read_bytes()).hexdigest()!=h:
                raise ValueError(f"Package file hash mismatch {name}")
    print(f"STATIC_PASS {len(files)} text files; Python syntax, LF and manifest")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--package",type=Path,required=True)
    args=p.parse_args()
    check(args.package)

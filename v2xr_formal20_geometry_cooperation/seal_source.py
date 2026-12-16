"""Freeze local provenance and create a standalone source-only deployment archive."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import tarfile
from zipfile import ZipFile

from .contract import HERE, REPO, digest, read, text_digest, write

G_ARCHIVE = "v2xr_geometry_ambiguity_resolution.zip"
G_SHA = "df51bbfadc534fa20da88d9656336058cb3b56fbe43eaa29135c2c889dd838b7"


def assemble():
    frozen = REPO / "HG" / G_ARCHIVE
    if digest(frozen) != G_SHA:
        raise ValueError("The exact archived G dependency source is required")
    with ZipFile(frozen) as archive:
        dependencies = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    # The checked-out D report has its own newer, internally sealed source identity.
    d_index = "v2xr_conditional_task_utility/SOURCE_SHA256.json"
    d_report = "v2xr_conditional_task_utility/analyze.py"
    local_d = read(REPO / d_index)
    for path, expected in (local_d["files"] | local_d["dependencies"]).items():
        if text_digest(REPO / path) != expected:
            raise ValueError(f"Checked-out D dependency is incompatible: {path}")
    refreshed = []
    for path in (d_index, d_report):
        current = (REPO / path).read_bytes().replace(b"\r\n", b"\n")
        if current != dependencies[path]:
            dependencies[path] = current
            refreshed.append(path)
    sources = {p.relative_to(REPO).as_posix(): p.read_bytes().replace(b"\r\n", b"\n")
               for p in HERE.rglob("*") if p.is_file() and p.suffix in (".py", ".json", ".sh", ".md")
               and p.name != "SOURCE_SHA256.json"}
    if sources.keys() & dependencies.keys():
        raise ValueError("Formal20 files overlap frozen dependencies")
    actual = read(REPO / "v2xr_official_repro/UPSTREAM.json")
    manifest = dict(schema=1, base_commit=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                    specification_sha256=text_digest(REPO / "FORMAL20_EXPERIMENT_SPEC.md"),
                    frozen_g_archive=G_ARCHIVE, frozen_g_sha256=G_SHA, upstream_commit=actual["commit"],
                    checked_out_d_report_overrides=refreshed,
                    upstream_evaluation_sha256=actual["files"]["opencood/utils/eval_utils_opv2v.py"],
                    files={key: sha256(value).hexdigest() for key, value in sources.items()},
                    dependencies={key: sha256(value).hexdigest() for key, value in dependencies.items()})
    for path, expected in manifest["dependencies"].items():
        p = REPO / path
        if not p.is_file() or text_digest(p) != expected:
            raise ValueError(f"Local frozen dependency differs: {path}")
    pin = HERE / "SOURCE_SHA256.json"
    write(pin, manifest)
    files = sources | dependencies | {pin.relative_to(REPO).as_posix(): pin.read_bytes()}
    target = HERE / "formal20_source.tar.gz"
    temp = target.with_suffix(".partial")
    with tarfile.open(temp, "w:gz", compresslevel=6) as archive:
        for name, value in sorted(files.items()):
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Invalid source archive path: {name}")
            entry = tarfile.TarInfo(f"formal20_source/{name}")
            entry.size = len(value)
            entry.mode = 0o755 if name.endswith(".sh") else 0o644
            archive.addfile(entry, BytesIO(value))
    with tarfile.open(temp) as archive:
        actual = {item.name.split("/", 1)[1]: sha256(archive.extractfile(item).read()).hexdigest()
                  for item in archive}
    if actual != {key: sha256(value).hexdigest() for key, value in files.items()}:
        raise ValueError("Deployment source archive failed verification")
    temp.replace(target)
    (HERE / "formal20_source.tar.gz.sha256").write_text(f"{digest(target)}  {target.name}\n",
                                                      encoding="ascii", newline="\n")
    print(f"{len(sources)} Formal20 sources plus {len(dependencies)} frozen dependency files; SHA-256 {digest(target)}")


if __name__ == "__main__":
    assemble()

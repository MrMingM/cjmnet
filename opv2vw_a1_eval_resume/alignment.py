"""Match published weather scans to the original Clean loader by physical key."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path


def annotation_geometry(vehicles):
    return {str(k): [obj[field] for field in ("location", "angle", "center", "extent")]
            for k, obj in vehicles.items()}


def metadata_relation(clean_file, weather_file):
    if not weather_file.exists():
        return "missing"
    original, observed = clean_file.read_bytes(), weather_file.read_bytes()
    if original == observed:
        return "identical"
    import yaml
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    try:
        left, right = (yaml.load(raw, Loader=loader) for raw in (original, observed))
    except yaml.YAMLError as exc:
        raise ValueError("Invalid OPV2V YAML") from exc
    a, b = left["lidar_pose"], right["lidar_pose"]
    if (len(a) != 6 or len(b) != 6 or not all(math.isfinite(float(x)) for x in (*a, *b))
            or any(abs(float(x)-float(y)) > 1e-5 for x, y in zip(a, b))):
        return "pose_conflict"
    if annotation_geometry(left["vehicles"]) != annotation_geometry(right["vehicles"]):
        return "target_metadata_diff"
    return "equivalent"


def weather_view(data, clean_root, weather_root):
    """Preserve the Clean database and change only required LiDAR paths in memory."""
    requested, requested_yaml = set(), set()
    audit = defaultdict(list)
    counts = defaultdict(int)
    identity = sha256()
    for scenario in data.scenario_database.values():
        for frames in scenario.values():
            for t, entry in frames.items():
                if t == "ego":
                    continue
                clean = Path(entry["lidar"])
                rel = clean.relative_to(clean_root)
                name = rel.as_posix()
                requested.add(name)
                yaml_rel = Path(entry["yaml"]).relative_to(clean_root)
                requested_yaml.add(yaml_rel)
                weather = weather_root / rel
                try:
                    resolved = weather.resolve(strict=True)
                    info = resolved.stat()
                    valid = (resolved.is_relative_to(weather_root) and resolved.is_file()
                             and info.st_size > 0 and not resolved.samefile(clean))
                except (OSError, RuntimeError):
                    valid = False
                if not valid:
                    audit["missing_or_invalid_pcd"].append(name)
                    continue
                weather_yaml = weather_root / yaml_rel
                try:
                    relation = metadata_relation(Path(entry["yaml"]), weather_yaml)
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    audit["invalid_yaml"].append(dict(path=yaml_rel.as_posix(), error=str(exc)))
                    relation = "invalid_yaml"
                if relation in ("missing", "target_metadata_diff", "pose_conflict"):
                    audit[relation + "_yaml"].append(yaml_rel.as_posix())
                counts[relation] += 1
                identity.update(json.dumps([name, str(resolved), info.st_size, info.st_mtime_ns, relation]).encode())
                entry["lidar"] = str(weather)
    available = {p.relative_to(weather_root).as_posix() for p in weather_root.glob("*/*/*.pcd")}
    extra_yaml = [p.relative_to(weather_root) for p in weather_root.glob("*/*/*.yaml")
                  if "additional" not in p.name and p.relative_to(weather_root) not in requested_yaml]
    return dict(weather_root=str(weather_root), required_pcd=len(requested),
                usable_pcd=len(requested) - len(audit["missing_or_invalid_pcd"]),
                extra_pcd=len(available - requested), extra_loader_style_yaml=len(extra_yaml),
                metadata_counts=dict(counts),
                inventory_sha256=identity.hexdigest(), issues=dict(audit))


def problem_count(audit):
    return sum(len(audit["issues"].get(key, []))
               for key in ("missing_or_invalid_pcd", "pose_conflict_yaml", "invalid_yaml"))

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from alignment import problem_count, weather_view


class PairingTests(unittest.TestCase):
    def make(self, tmp):
        clean = Path(tmp) / "clean"
        fog = Path(tmp) / "fog"
        for split in (clean, fog):
            for cav in ("0", "1"):
                (split / "scene" / cav).mkdir(parents=True)
                (split / "scene" / cav / "001.pcd").write_bytes(b"native scan")
        (fog / "scene" / "1" / "002.pcd").write_bytes(b"extra")
        (fog / "scene" / "1" / "002.yaml").write_bytes(b"extra")
        data = {}
        annotation = "lidar_pose: [0, 0, 0, 0, 0, 0]\nvehicles: {}\n"
        for cav in ("0", "1"):
            dest = clean / "scene" / cav
            (dest / "001.yaml").write_text(annotation, encoding="utf-8")
            data[cav] = {"001": {"yaml": str(dest / "001.yaml"), "lidar": str(dest / "001.pcd")},
                         "ego": cav == "0"}
        return clean, fog, SimpleNamespace(scenario_database={0: data}), annotation

    def test_missing_yaml_and_extra_timestamp_leave_canonical_coverage(self):
        with TemporaryDirectory() as tmp:
            clean, fog, data, _ = self.make(tmp)
            audit = weather_view(data, clean, fog)
            self.assertEqual(problem_count(audit), 0)
            self.assertEqual(audit["usable_pcd"], 2)
            self.assertEqual(audit["extra_pcd"], 1)
            self.assertEqual(audit["extra_loader_style_yaml"], 1)
            self.assertEqual(audit["metadata_counts"]["missing"], 2)
            row = data.scenario_database[0]["1"]["001"]
            self.assertEqual(Path(row["lidar"]), fog / "scene/1/001.pcd")
            self.assertEqual(Path(row["yaml"]), clean / "scene/1/001.yaml")

    def test_missing_pcd_and_pose_conflict_stop_full_evaluation(self):
        with TemporaryDirectory() as tmp:
            clean, fog, data, annotation = self.make(tmp)
            (fog / "scene/0/001.yaml").write_text(annotation.replace("[0,", "[11,"), encoding="utf-8")
            (fog / "scene/1/001.pcd").unlink()
            audit = weather_view(data, clean, fog)
            self.assertEqual(problem_count(audit), 2)
            self.assertEqual(audit["issues"]["missing_or_invalid_pcd"], ["scene/1/001.pcd"])
            self.assertEqual(audit["issues"]["pose_conflict_yaml"], ["scene/0/001.yaml"])

    def test_target_metadata_difference_is_recorded_and_clean_labels_remain(self):
        with TemporaryDirectory() as tmp:
            clean, fog, data, annotation = self.make(tmp)
            changed = annotation.replace("{}", "{10: {location: [1,2,3], angle: [0,0,0], center: [0,0,0], extent: [1,1,1]}}")
            (fog / "scene/0/001.yaml").write_text(changed, encoding="utf-8")
            audit = weather_view(data, clean, fog)
            self.assertEqual(problem_count(audit), 0)
            self.assertEqual(audit["issues"]["target_metadata_diff_yaml"], ["scene/0/001.yaml"])


if __name__ == "__main__":
    unittest.main()

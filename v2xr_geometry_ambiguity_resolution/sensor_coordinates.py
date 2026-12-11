"""Register the exact native inverse coordinates against a full collated batch."""
import numpy as np
import torch

from gspr_context_propagation_a7.common import patched
from v2xr_conditional_task_utility import data as inherited
from v2xr_ctu_failure_diagnostics.geometry import invert_slots, sensor_method


class BatchSensorTrace(inherited.CloudTrace):
    """E's inverse with a per-attempt ledger for the native training fallback."""
    def read_item(self, index):
        native = self.native
        read_car, retrieve, slots = native.get_item_single_car, native.retrieve_base_data, inherited.native_slots
        cars = []

        def fresh(*args, **kwargs):
            cars.clear()
            return retrieve(*args, **kwargs)

        def car(selected, *args):
            result = read_car(selected, *args)
            m = np.asarray(selected["params"]["transformation_matrix"], dtype=np.float64)
            v = result["processed_lidar_features"]["voxel_features"]
            xyz, audit = (None, None) if len(v) else invert_slots(
                v, np.full(v.shape[:2], -1), selected["lidar_np"], m)
            cars.append(dict(cav=str(selected["id"]), matrix=m.copy(), raw=selected["lidar_np"], xyz=xyz, audit=audit))
            return result

        def traced(pre, tracer, points, ids):
            packed = slots(pre, tracer, points, ids)
            last = cars[-1]
            if last["xyz"] is not None:
                raise ValueError("Duplicate voxel trace for a native LiDAR stream")
            last["xyz"], last["audit"] = invert_slots(
                packed.features["voxel_features"], packed.ids, last["raw"], last["matrix"])
            return packed

        with patched(native, "retrieve_base_data", fresh), patched(native, "get_item_single_car", car), \
                patched(inherited, "native_slots", traced):
            result, rows, attempts = super().read_item(index)
        if not np.allclose(cars[0]["matrix"], np.eye(4), rtol=0, atol=1e-6):
            raise ValueError("Native ego does not lead the sensor roster")
        for row, traced_car in zip(rows, cars, strict=True):
            if (row["cav"] != traced_car["cav"] or
                    not np.allclose(row["sensor_xy"], traced_car["matrix"][:2, 3])):
                raise ValueError("Native transform does not match the selected CAV")
            xyz = traced_car["xyz"]
            if xyz is None or xyz.shape != row["lidar"]["voxel_features"].shape[:2] + (3,):
                raise ValueError("Missing sensor-space coordinates for native slots")
            row.update(sensor_xyz=xyz, sensor_matrix=traced_car["matrix"].tolist(), sensor_audit=traced_car["audit"])
        return result, rows, attempts


def attach(dataset):
    dataset.tracer = BatchSensorTrace(dataset.native, dataset.tracer.source)
    return dataset


def registered(ego, scenes):
    rows = [row for scene in scenes for row in scene]
    if ego["record_len"].tolist() != [len(scene) for scene in scenes]:
        raise ValueError("Sensor CAV scene order differs from native record_len")
    coords = ego["processed_lidar"]["voxel_coords"].numpy()
    expected = np.concatenate([
        np.pad(row["lidar"]["voxel_coords"], ((0, 0), (1, 0)), constant_values=i)
        for i, row in enumerate(rows)
    ])
    if not np.array_equal(expected, coords):
        raise ValueError("Sensor slot coordinates do not follow native voxel order")
    xyz = np.concatenate([row["sensor_xyz"] for row in rows])
    return torch.from_numpy(xyz), [[
        dict(cav=row["cav"], matrix=row["sensor_matrix"], **row["sensor_audit"]) for row in scene
    ] for scene in scenes]

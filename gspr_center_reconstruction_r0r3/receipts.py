"""Stream and verify complete frame receipts without retaining grids or predictions in RAM."""
from gspr_context_propagation_a7.common import receipt
from gspr_joint_degradation_diagnostics.common import checked_complete

from .common import digest, identity, read, require, write


def frame_scope(folder, request, frames, inputs, run, publish, verify, resume):
    contract = dict(request=request, id=identity(request))
    path = folder / "CONTRACT.json"
    if path.is_file():
        if not resume or read(path) != contract:
            raise ValueError(f"Evaluation requires RESUME=1 with the original contract: {folder}")
    elif folder.exists() and any(x.name != "CONTRACT.json.partial" for x in folder.iterdir()):
        raise ValueError(f"Unowned evaluation folder: {folder}")
    else:
        write(path, contract)
    sealed = checked_complete(folder, contract["id"]) if (folder / "COMPLETE.json").is_file() else None
    index = {}
    for i, key in enumerate(frames, 1):
        name = f"{i:04d}.json"
        file = folder / "frames" / name
        bind = dict(contract=contract["id"], frame=list(key), assets=inputs(key))
        if file.is_file():
            receipt(file, bind)
            label = "REUSE"
        elif sealed:
            raise ValueError(f"Sealed frame missing: {file}")
        else:
            print(f"START frame {i}/{len(frames)} {key}", flush=True)
            receipt(file, bind, run(key, bind["assets"]))
            label = "PASS"
        index[name] = digest(file)
        print(f"{label} frame {i}/{len(frames)} {key}", flush=True)
    verify()
    if sealed:
        if read(folder / "RESULT_INDEX.json") != index:
            raise ValueError("Sealed frame hashes differ")
        return
    write(folder / "RESULT_INDEX.json", index)
    reports = publish(load(folder, contract, index))
    write(
        folder / "COMPLETE.json",
        dict(
            status="PASSED",
            contract=contract["id"],
            frames=len(frames),
            outputs={n: digest(folder / n) for n in ("RESULT_INDEX.json", *reports)},
        ),
    )
    print(f"PASS reports committed {folder}", flush=True)


def load(folder, contract, index):
    frames = contract["request"]["frames"]
    if len(index) != len(frames):
        raise ValueError("Incomplete indexed frames")
    for i, key in enumerate(frames, 1):
        name = f"{i:04d}.json"
        file = folder / "frames" / name
        require(file, index[name])
        row = read(file)
        if (
            row["key"]["contract"] != contract["id"]
            or row["key"]["frame"] != key
            or row["payload"]["frame"] != key
            or identity(row["payload"]) != row["sha"]
        ):
            raise ValueError(f"Frame identity mismatch {file}")
        yield row


def scope_frames(folder, expected, source, weight):
    checked_complete(folder)
    contract = read(folder / "CONTRACT.json")
    req = contract["request"]
    if req["variant"] != expected or req["code"] != source or req["weight"] != weight:
        raise ValueError(f"Scope provenance changed: {folder}")
    return load(folder, contract, read(folder / "RESULT_INDEX.json"))

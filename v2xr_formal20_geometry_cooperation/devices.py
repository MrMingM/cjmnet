"""Verify physical PCI identities and collect optional occupancy telemetry."""
import ast
from decimal import Decimal, ROUND_CEILING
import json
import os
import re
import subprocess
from time import sleep

FILTER = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
PCI = r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]"
PID_BLOCK = re.compile(r"^[ \t]*PID[ \t]*:[ \t]*(\d+)[ \t]*\r?$", re.M | re.I)
NO_PROCESSES = re.compile(
    r"\bno\s+(?:KFD\s+)?(?:compute\s+)?(?:PIDs?|process(?:es)?)"
    r"(?=\s+(?:currently running|found|detected)\b|[.: \t]*\r?$)", re.M | re.I)
PROCESS_ERROR = re.compile(r"\b(?:unable to|failed to|permission denied|error\s*:)", re.I)
DRM_PID = re.compile(r"^[ \t]*PID +(\d+) +is using +(\d+) +DRM device\(s\):?[ \t]*\r?$", re.M | re.I)


def environment(card=None):
    env = {k: v for k, v in os.environ.items() if k not in FILTER}
    if card is not None:
        env["ROCR_VISIBLE_DEVICES"] = str(card)
    return env


def card_list(raw):
    values = tuple(map(int, raw.split(",")))
    if len(values) != 4 or len(set(values)) != 4 or min(values) < 0:
        raise ValueError("GPU_LIST requires exactly four different nonnegative physical card IDs")
    return values


def smi(*args, track_pid=False):
    command = ["rocm-smi", *args]
    options = dict(env=environment(), text=True, stderr=subprocess.STDOUT)
    if not track_pid:
        return subprocess.check_output(command, timeout=20, **options)
    with subprocess.Popen(command, stdout=subprocess.PIPE, **options) as child:
        try:
            output, _ = child.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            child.kill()
            child.communicate()
            raise
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command, output=output)
        return output, child.pid


def pid_blocks(text):
    headers = list(PID_BLOCK.finditer(text))
    declared = re.findall(r"(?mi)^[ \t]*PID[ \t]*:", text)
    if len(headers) != len(declared) or len({int(m[1]) for m in headers}) != len(headers):
        raise ValueError(f"Malformed or duplicate PID blocks: {text}")
    return {int(h[1]): text[h.end():headers[i+1].start() if i+1 < len(headers) else len(text)]
            for i, h in enumerate(headers)}


def values_in(text, label, pattern):
    matches = re.findall(rf"(?mi)^[ \t]*(?:{label})[ \t]*:[ \t]*([^\r\n]*)", text)
    if not matches:
        return None
    fields = []
    for match in matches:
        value = match.strip().lower()
        if value.startswith("["):
            values = ast.literal_eval(value)
            if not isinstance(values, list) or any(type(v) not in (str, int) for v in values):
                raise ValueError(f"Invalid {label}: {match}")
            values = list(map(str, values))
        else:
            values = re.split(r"[, \t]+", value) if value else []
        if not all(re.fullmatch(pattern, v) for v in values):
            raise ValueError(f"Invalid {label}: {match}")
        fields.append(set(values))
    if any(field != fields[0] for field in fields):
        raise ValueError(f"Conflicting {label} fields: {text}")
    return fields[0]


def block_cards(block, pci_cards):
    indices = values_in(block, r"(?:HCU|GPU)\s+Index|GPU\(s\)|GPU\s+indices|GPUs", r"\d+")
    buses = values_in(block, r"PCI\s+BUS", PCI)
    index_cards = set(map(int, indices or ()))
    if pci_cards is not None and (unknown := index_cards.difference(pci_cards.values())):
        raise ValueError(f"Unknown physical card indices: {unknown}")
    if buses:
        if pci_cards is None or buses - pci_cards.keys():
            raise ValueError(f"Unmapped PCI addresses: {sorted(buses)}")
        mapped = {pci_cards[bus] for bus in buses}
        if index_cards and index_cards != mapped:
            raise ValueError(f"PCI and physical index mappings differ: {block}")
        return mapped
    return index_cards


def empty_mapping(block):
    indices = values_in(block, r"(?:HCU|GPU)\s+Index", r"\d+")
    buses = values_in(block, r"PCI\s+BUS", PCI)
    gpu_ids = values_in(block, "GPUID", r"\d+|0x[0-9a-f]+")
    return indices == set() and buses == set() and not gpu_ids


def zero_vram(block):
    memory = values_in(block, r"VRAM\s+USED\(MiB\)", r"\d+(?:\.\d+)?")
    return None if memory is None else bool(memory) and all(float(value) == 0 for value in memory)


def pid_devices(locations, pid, pci_cards, *, scoped=True):
    if PROCESS_ERROR.search(locations):
        raise ValueError(f"Cannot map ROCm PID {pid} to physical cards: {locations}")
    blocks = pid_blocks(locations)
    if blocks:
        if pid not in blocks:
            raise ValueError(f"ROCm returned a different PID: {locations}")
        block = blocks[pid]
        mapped = block_cards(block, pci_cards)
        if mapped or (empty_mapping(block) and zero_vram(block) is not False):
            return mapped
        raise ValueError(f"Unverifiable ROCm device mapping for PID {pid}: {locations}")

    # Standard ROCm also reports a count followed by a list of physical indices.
    headers = list(DRM_PID.finditer(locations))
    if headers:
        for index, match in enumerate(headers):
            if int(match[1]) != pid:
                continue
            end = headers[index+1].start() if index+1 < len(headers) else len(locations)
            payload = locations[match.end():end].split("===", 1)[0]
            mapped = {int(n) for n in re.findall(r"\b\d+\b", payload)}
            if len(mapped) == int(match[2]) and (pci_cards is None or mapped <= set(pci_cards.values())):
                return mapped
        raise ValueError(f"Incomplete ROCm mapping for PID {pid}: {locations}")

    if not scoped:
        raise ValueError(f"No explicit mapping for PID {pid} in the full ROCm device listing")
    mapped = block_cards(locations, pci_cards)
    mapped |= {int(n) for n in re.findall(r"(?mi)^[ \t]*(?:HCU|GPU)\[(\d+)\]", locations)}
    if mapped and (pci_cards is None or mapped <= set(pci_cards.values())):
        return mapped
    if not mapped and NO_PROCESSES.search(locations):
        return set()
    raise ValueError(f"Cannot map ROCm PID {pid} to physical cards: {locations}")


def process_snapshot(text):
    if PROCESS_ERROR.search(text):
        raise ValueError(f"Cannot establish ROCm process inventory: {text}")
    blocks = pid_blocks(text)
    processes = blocks or dict.fromkeys(map(int, re.findall(r"(?m)^[ \t]*(\d+)[ \t]+\S+", text)))
    if not processes and not NO_PROCESSES.search(text):
        raise ValueError(f"Cannot establish ROCm process inventory: {text}")
    return processes


def scan_processes():
    text, scanner_pid = smi("--showpids", track_pid=True)
    processes = process_snapshot(text)
    block = processes.get(scanner_pid)
    if block is not None and empty_mapping(block) and zero_vram(block) is True:
        sdma = values_in(block, "SDMA USED", r"\d+(?:\.\d+)?")
        if sdma is None or (sdma and all(float(value) == 0 for value in sdma)):
            # communicate() has already reaped this exact command. It is not a
            # persistent external user of a card, even if KFD listed it during the scan.
            del processes[scanner_pid]
            print(f"ROCm inventory omitted its own exited query PID {scanner_pid} (empty device mapping, zero VRAM)",
                  flush=True)
    return processes, scanner_pid


def command_failure(error):
    raw = getattr(error, "output", None) or getattr(error, "stderr", None)
    return f"{error}\n{raw}" if raw else str(error)


def unsupported_pid_query(output):
    return bool(re.search(r"(?:invalid|invlaid|unknown|unrecognized)\s+(?:arguments?|options?)"
                          r"[^\r\n]*--showpidgpus\b", output, re.I))


def refresh_failed_queries(pci_cards, resolved, failures):
    """Use the global device lookup when available and resample the complete process list."""
    if all(unsupported_pid_query(output) for output in failures.values()):
        locations = None
        global_error = "Global device query skipped because ROCm rejected the --showpidgpus option"
    else:
        try:
            locations = smi("--showpidgpus")
        except subprocess.SubprocessError as exc:
            locations = None
            global_error = command_failure(exc)
        else:
            global_error = locations
    for attempt in range(3):
        if attempt:
            sleep(.25 * attempt)
        try:
            latest, scanner = scan_processes()
        except (ValueError, subprocess.SubprocessError) as exc:
            raise ValueError(
                f"Cannot refresh ROCm process inventory: {command_failure(exc)}\n"
                f"Failed PID queries: {list(failures.values())}\nGlobal query: {global_error}") from exc
        pending = {}
        for pid, block in latest.items():
            try:
                direct = block_cards(block, pci_cards) if block is not None else set()
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f"Inconsistent ROCm mapping for PID {pid}: {exc}\n{block or ''}") from exc
            if direct:
                resolved.setdefault(pid, set()).update(direct)
                continue
            try:
                # A global "no processes" message can't resolve a PID still present.
                if locations is None:
                    raise ValueError("No full ROCm device mapping available")
                mapped = pid_devices(locations, pid, pci_cards, scoped=False)
                if not mapped and (block is None or not empty_mapping(block) or zero_vram(block) is not True):
                    raise ValueError("The process lacks a confirmed empty mapping and zero VRAM")
                resolved.setdefault(pid, set()).update(mapped)
            except (ValueError, SyntaxError) as exc:
                pending[pid] = f"{exc}\n{block or ''}"
        if not pending:
            break
    if pending:
        details = "\n".join(f"Cannot map ROCm PID {pid} after refreshing (query PID {scanner}): {reason}"
                            for pid, reason in pending.items())
        raise ValueError(f"{details}\nFailed PID queries: {list(failures.values())}\nGlobal query: {global_error}")
    for pid in failures:
        if pid not in latest:
            print(f"ROCm PID {pid} no longer appears in the refreshed process inventory", flush=True)
        else:
            print(f"ROCm PID {pid} resolved after refreshing: physical cards {sorted(resolved[pid])}", flush=True)


def occupied_pids(cards, rows=None):
    pci_cards = None
    if rows is not None:
        pci_cards = {}
        for key, row in rows.items():
            if not re.fullmatch(r"card\d+", key):
                continue
            pci = row["PCI Bus"].lower()
            if not re.fullmatch(PCI, pci) or pci in pci_cards:
                raise ValueError(f"Cannot identify physical ROCm device {key}: {row}")
            pci_cards[pci] = int(key[4:])
    processes, scanner = scan_processes()
    resolved, failures = {}, {}
    for pid, block in processes.items():
        try:
            mapped = block_cards(block, pci_cards) if block is not None else set()
            if not mapped:
                try:
                    locations = smi("--showpidgpus", str(pid))
                except subprocess.CalledProcessError as exc:
                    rejected = command_failure(exc)
                    if not unsupported_pid_query(rejected):
                        raise
                    try:
                        locations = smi("--showpidhcus", str(pid))
                        mapped = pid_devices(locations, pid, pci_cards)
                    except (ValueError, SyntaxError, subprocess.SubprocessError) as vendor:
                        failures[pid] = f"{rejected}\n--showpidhcus: {command_failure(vendor)}"
                        continue
                else:
                    mapped = pid_devices(locations, pid, pci_cards)
                if not mapped and (block is None or not empty_mapping(block) or zero_vram(block) is not True):
                    raise ValueError("The process has no independently confirmed empty device mapping and zero VRAM")
        except subprocess.CalledProcessError as exc:
            failures[pid] = command_failure(exc)
            continue
        except (ValueError, SyntaxError, subprocess.SubprocessError) as exc:
            raise ValueError(f"Cannot map ROCm PID {pid} to physical cards: {exc}\n"
                             f"Query PID {scanner}\n{block or ''}") from exc
        resolved[pid] = mapped
    if failures:
        refresh_failed_queries(pci_cards, resolved, failures)
    result = {card: [] for card in cards}
    for pid, mapped in resolved.items():
        for card in mapped & result.keys():
            result[card].append(pid)
    return result


def used_vram_bytes(data, card):
    units = {"vram total used memory (b)": 1, "vram total used memory (mib)": 2**20}
    readings = []
    for key, raw in data.items():
        factor = units.get(key.casefold())
        if factor is None:
            continue
        value = str(raw).strip()
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value):
            raise ValueError(f"Invalid used VRAM on physical GPU {card}: {key}={value!r}")
        readings.append(int((Decimal(value) * factor).to_integral_value(rounding=ROUND_CEILING)))
    if not readings:
        raise ValueError(f"Missing used VRAM in bytes or MiB on physical GPU {card}: {sorted(data)}")
    # Never prefer a zero reading if another supported unit reports occupation.
    return max(readings)


def inventory(cards, *, require_idle=False, observe_occupancy=False):
    identity_args = ("--showbus", "--showuniqueid", "--showproductname")
    vram_query_error = None
    try:
        rows = json.loads(smi(*identity_args, "--showmeminfo", "vram", "--json"))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        if require_idle:
            raise
        vram_query_error = command_failure(exc)
        rows = json.loads(smi(*identity_args, "--json"))
    pids = dict.fromkeys(cards)
    pid_error = None
    if require_idle or observe_occupancy:
        try:
            pids = occupied_pids(cards, rows)
        except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
            if require_idle:
                raise
            pid_error = command_failure(exc)
    result = {}
    for card in cards:
        data = rows[f"card{card}"]
        fields = {key.casefold(): value for key, value in data.items()}
        pci = fields["pci bus"].lower()
        uuid = str(fields.get("unique id") or fields.get("gpu unique id") or "")
        name = fields.get("card series") or fields.get("card model") or fields.get("device name")
        if not re.fullmatch(PCI, pci) or not uuid or not name:
            raise ValueError(f"Unverified device name/PCI/UUID for physical GPU {card}: {data}")
        used, memory_error = None, vram_query_error
        if memory_error is None:
            try:
                used = used_vram_bytes(data, card)
            except ValueError as exc:
                if require_idle:
                    raise
                memory_error = str(exc)
        result[card] = dict(physical=card, logical=0, pci=pci, uuid=uuid, name=name,
                            used_bytes=used, pids=pids[card], raw=data,
                            occupancy_errors={k: v for k, v in (("vram", memory_error), ("pids", pid_error)) if v})
    if require_idle and any(row["used_bytes"] or row["pids"] for row in result.values()):
        raise ValueError(f"Requested cards are occupied: {result}")
    return result


def worker_device(card):
    import torch
    from gspr_d1_observability_repair.runner import device_pci

    if any(k in os.environ for k in FILTER[1:]) or os.environ.get(FILTER[0]) != str(card):
        raise ValueError("GPU worker isolation changed")
    row = inventory((card,))[card]
    actual = device_pci()
    if actual != row["pci"]:
        raise ValueError(f"Physical {card} PCI {row['pci']} differs from process cuda:0 PCI {actual}")
    torch.cuda.set_device(0)
    return row | {"torch_name": torch.cuda.get_device_name(0)}

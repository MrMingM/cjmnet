"""Check the deployed official source, archived LR0 inputs and physical HCU."""
import ctypes
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys

from common import atomic_json, read_json, sha256
from inputs import DATA, TRAIN_MANIFEST, VAL_MANIFEST
from runtime import RUNTIME

HERE = Path(__file__).resolve().parent
LR0 = DATA / 'logs/v2xr-lr0-v3'
BASE_HASHES = {
    'CONTRACT.json': '5479e679e12f5dda760d55d8039c22d99e38e73a2f30ddc550372d705f4bf652',
    'config.yaml': '4b8a3626d6fa94fd4ef841ba67dddb01f6030f2c964d0ed2d142c60eca8d59b9',
    'DATA.json': '0615a36a5ad056cba1053b91ffd406af1b6c0d03cb589c6e0201a09d99a7beab',
    'FINAL_RESULTS.json': 'c98d327ab834535916e5f3bc5dfd0ba94afda09fb16730c06d81d46c598e9758',
    'epochs/18/weights.pth': '0eb0ec8bd6a6e0bc368c7cc8aacd49a33cfe014413463f8b314fdbf76c6defd2',
}
OFFICIAL_CONFIG = 'opencood/hypes_yaml/V2X-R/L_4DR_Fusion_with_MDD/V2XR_AttFuse.yaml'
PCI_BUS = '0000:0a:00.0'
UNIQUE_ID = '71010022e8ce3841'


def bind(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f'Pinned evidence differs: {path}')
    else:
        atomic_json(path, value)


def device_preflight(root):
    if (socket.gethostname().split('.')[0] != 'admin1'
            or os.environ.get('ROCR_VISIBLE_DEVICES') != '1'
            or any(k in os.environ for k in ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES'))
            or sys.version_info[:2] != (3, 10)
            or Path(sys.executable).resolve().parent.parent.name != 'opencood'):
        raise RuntimeError('Require admin1, Python 3.10 opencood, and only the physical card 1 mask')
    cards = json.loads(subprocess.check_output(
        ['rocm-smi', '--showbus', '--showuniqueid', '--showuse', '--showmeminfo', 'vram', '--json'], text=True))
    row = cards['card1']
    if row['PCI Bus'].lower() != PCI_BUS or row['Unique ID'].lower() != UNIQUE_ID:
        raise RuntimeError(f'Unexpected device in physical slot 1: {row}')
    pids = subprocess.check_output(['rocm-smi', '--showpids'], text=True)
    if (PCI_BUS in pids.lower() or re.search(r"HCU Index:.*['\"]1['\"]", pids)
            or float(row['HCU use (%)']) > 0 or int(row['vram Total Used Memory (MiB)']) > 16):
        raise RuntimeError(f'Physical GPU 1 is occupied: {row}')
    available_kib = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:')))
    disk = shutil.disk_usage(root).free
    if disk < 16 * 2**30 or available_kib < 16 * 2**20:
        raise RuntimeError('Require 16 GiB available RAM and output disk space')
    run = dict(physical_card_before_start=row, ram_available_bytes=available_kib * 1024,
               disk_available_bytes=disk, log_root=str(root))
    atomic_json(root / 'PREFLIGHT_LATEST.json', run)
    return run


def map_device():
    import torch

    if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Require exactly one visible ROCm device')
    libs = [row.split()[-1] for row in Path('/proc/self/maps').read_text().splitlines() if '/libamdhip64.so' in row]
    hip = ctypes.CDLL(libs[0] if libs else 'libamdhip64.so')
    bus = ctypes.create_string_buffer(32)
    if hip.hipDeviceGetPCIBusId(bus, len(bus), 0) or bus.value.decode().lower() != PCI_BUS:
        raise RuntimeError('HIP logical device 0 maps to a different physical card')
    probe = torch.ones(2**20, device='cuda:0')
    torch.cuda.synchronize()
    pids = subprocess.check_output(['rocm-smi', '--showpids'], text=True).lower()
    process = re.search(rf'(?m)^pid: {os.getpid()}\s*\n(.*?)(?=\npid:|\Z)', pids, re.S)
    if process is None or PCI_BUS not in process.group(1):
        raise RuntimeError('Process card mapping was not confirmed by rocm-smi')
    del probe
    return dict(physical=1, logical='cuda:0', pci=PCI_BUS, unique_id=UNIQUE_ID, process_pid=os.getpid(),
                gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), hip=torch.version.hip,
                python=sys.version, memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                package_versions={p: metadata.version(p) for p in (
                    'numpy', 'shapely', 'open3d', 'PyYAML', 'timm', 'torchvision')})


def audit_sources(root):
    from v2xr_lidar_radar_baseline.run import source_contract

    pinned = read_json(HERE / 'official_sources.json')
    differences = {}
    for name, digest in pinned['files'].items():
        path = RUNTIME / name
        actual = sha256(path) if path.is_file() else None
        if actual != digest:
            differences[name] = dict(expected=digest, observed=actual)
    if differences:
        atomic_json(root / 'SOURCE_DIFF.json', differences)
        raise ValueError('Deployed official MDD source differs from the pinned release')
    for name, digest in BASE_HASHES.items():
        if sha256(LR0 / name) != digest:
            raise ValueError(f'Historical LR0 file differs: {name}')
    historical = read_json(LR0 / 'CONTRACT.json')['sources']
    actual = source_contract()
    if actual != historical:
        for group in ('lr0', 'legacy', 'runtime'):
            for name in sorted(actual[group].keys() | historical[group].keys()):
                a, b = actual[group].get(name), historical[group].get(name)
                if a != b:
                    differences[f'{group}/{name}'] = dict(expected=b, observed=a)
        atomic_json(root / 'SOURCE_DIFF.json', differences)
        raise ValueError('Current environment differs from the archived LR0 source contract')
    data = read_json(LR0 / 'DATA.json')
    for split, location, frames in (('train', TRAIN_MANIFEST, 8083), ('validate', VAL_MANIFEST, 829)):
        receipt = data['splits'][split]
        if receipt['frames'] != frames or receipt['input_manifest_sha256'] != sha256(location):
            raise ValueError(f'Accepted LR0 {split} manifest or count differs')
    reference = LR0 / 'final_evaluation'
    final = read_json(LR0 / 'FINAL_RESULTS.json')['evaluation']
    for filename in ('gt_manifest.json', 'per_frame_metrics.jsonl', 'prediction_manifest.json'):
        if sha256(reference / filename) != final['artifacts'][filename]:
            raise ValueError(f'Archived LR0 evaluation differs: {filename}')
    # Individual archived predictions are rechecked if used for target diagnostics.
    return pinned, data, dict(lr0=BASE_HASHES, sources=actual,
                             lr0_evaluation=final['artifacts'], lr0_data=sha256(LR0 / 'DATA.json'))


def configure(root):
    import yaml

    baseline = yaml.safe_load((LR0 / 'config.yaml').read_text(encoding='utf-8'))
    official = yaml.safe_load((RUNTIME / OFFICIAL_CONFIG).read_text(encoding='utf-8'))
    recipe = yaml.safe_load((HERE / 'configs/r1_fair.yaml').read_text())
    if recipe != dict(name='V2XR_R1_Fair', training_seed=20261017, inference_seeds=[20261016, 20261018, 20261019],
                      batch_size=8, epochs=20, workers=16, train_frames=8083, validation_frames=829,
                      fixed_targets=6235, physical_gpu=1, selection='Clean O AP70', denoise_loss_epoch_argument=1):
        raise ValueError('R1-Fair recipe differs')
    if baseline['train_params'] != dict(batch_size=8, epoches=20, eval_freq=1, save_freq=1):
        raise ValueError('R1 must inherit the LR0 20-epoch batch-8 schedule')
    for key in ('fov', 'preprocess', 'postprocess', 'data_augment', 'lr_scheduler'):
        if baseline[key] != official[key]:
            raise ValueError(f'Official MDD and LR0 settings differ for {key}')
    if (baseline['fusion']['core_method'] != official['fusion']['core_method']
            or baseline['fusion']['args'] != {'proj_first': True} or official['fusion']['args'] != []):
        raise ValueError('Unexpected projection settings')
    args = dict(official['model']['args'])
    mdd = args.pop('mdd_block')
    if args != baseline['model']['args'] or mdd['diffusion']['num_diffusion_timesteps'] != 3:
        raise ValueError('Official MDD detector settings or diffusion steps differ')
    baseline.update(name=recipe['name'], model=official['model'], loss=official['loss'], use_DeLidar=False)
    config = root / 'config.yaml'
    text = yaml.safe_dump(baseline, sort_keys=False)
    if config.exists() and config.read_text(encoding='utf-8') != text:
        raise ValueError('Existing effective R1 config differs')
    if not config.exists():
        config.write_text(text, encoding='utf-8', newline='\n')
    return config, recipe

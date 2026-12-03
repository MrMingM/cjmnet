"""Bind the actual P4/P3 receipts, model bytes, native modules and frame coverage."""
from pathlib import Path

from gspr_context_propagation_a7.common import HERE as A7, paths as a7_paths
from gspr_stage2_supervision_validation import preflight as stage2
from gspr_stage2_supervision_validation.common import bound, seal

from .common import checked, digest, protect, read, require, write


def completed(path):
    if not checked(path):
        raise ValueError(f'Expected a completed historical experiment: {path}')
    return read(path / 'CONTRACT.json')['request']


def run(loc, folder, cfg, code, resume):
    p4 = loc['p4'] / 'pilot'
    parent = completed(p4/'p4b_S1')
    summary = read(p4/'p4b_S1/TRAINING_LOSS_REPORT.json')
    pair = completed(p4/'pair')
    pair_record = read(p4/'pair/TRAIN_PAIR.json')
    if (parent['variant'] != 'S1' or summary['variant'] != 'S1' or summary['mode'] != 'pilot' or
            summary['selected_epoch'] != 3 or summary['shared']['init_model'] != 'M1' or summary['shared'] != parent['shared'] or
            summary['lambda_used'] <= 0 or summary['lambda_used'] != summary['shared']['point_weight'] or
            summary['shared']['seed'] != cfg['seed'] or summary['shared']['batch'] != cfg['batch_size'] or
            summary['shared']['lr'] != cfg['learning_rate'] or pair['mode'] != 'pilot' or pair_record['status'] != 'verified' or
            pair_record['weights']['S1'] != summary['weight_sha256']):
        raise ValueError('P4 S1 and its paired, supervised final-epoch checkpoint were not authenticated')
    s1 = (p4/'p4b_S1'/summary['weight']).resolve()
    require(s1, summary['weight_sha256'])
    eval_folder = p4/'p4c_S1'
    scope = completed(eval_folder)
    if (scope['model'] != 'S1' or scope['weight'] != summary['weight_sha256'] or len(scope['frames']) != 180 or
            len({x[0] for x in scope['frames']}) != 6 or len(scope['probes']) != 30):
        raise ValueError('P4c did not measure the registered S1 and 180-frame scope')
    completed(p4/'source')
    audit_file = p4/'source/TRAIN_SOURCE_LABEL_AUDIT.json'
    audit = read(audit_file)
    if audit['status'] != 'verified' or audit['manifest_sha256'] != summary['shared']['train_manifest']:
        raise ValueError('S1 does not bind the accepted Train source manifest')
    history = read(p4/'preflight/PREFLIGHT.json')
    completed(p4/'preflight')
    m1 = history['models']['M1']
    expected_weight = stage2.read(stage2.REPO/'gspr_stage2_supervision_validation/config.json')['models']['M1']['weight']
    if m1 != summary['shared']['init'] or m1.get('weight') != expected_weight:
        raise ValueError('Historical M1 does not match the S1 initialization record')
    paths = a7_paths()
    train = Path(history['train_root']).resolve()
    protect(loc['root'], [train, s1, *(p for k, p in paths.items() if k != 'output')])
    require(train/'manifest.json', audit['manifest_sha256'])

    # Record D1's separate dependency without blocking the independent LiDAR jobs.
    from .diagnostics.scorw import report_gate

    p3 = loc['p3']
    try:
        p3_run = completed(p3)
        if p3_run['task'] != 'scorw' or p3_run['mode'] != 'pilot' or len(p3_run['frames']) != 270:
            raise ValueError('P3 does not have the original 270-frame Pilot contract')
        frozen = {k: p3_run['base'][k] for k in ('model', 'data', 'clean', 'val_manifest')}
        p3_record = dict(status='verified', contract=digest(p3/'CONTRACT.json'), audit=report_gate(p3), **frozen)
    except (OSError, ValueError, KeyError) as exc:
        p3_record = dict(status='unavailable', reason=str(exc))
    report = dict(code=code, s1=str(s1), s1_sha256=summary['weight_sha256'], s1_training=digest(p4/'p4b_S1/COMPLETE.json'),
                  m1=m1, point_weight=summary['lambda_used'], eval_folder=str(eval_folder),
                  frames=scope['frames'], probes=scope['probes'], fixed=scope['fixed'], official_modules=scope['native'],
                  train=str(train), train_audit=str(audit_file), train_audit_sha256=digest(audit_file),
                  paths={k: str(p) for k, p in paths.items()}, p3=p3_record)
    contract = bound(folder, report, resume)
    if not checked(folder):
        write(folder/'PREFLIGHT.json', report)
        seal(folder, contract, ('PREFLIGHT.json',))


def runtime(report):
    from gspr_context_propagation_a7.model_adapter import Runtime

    paths = {k: Path(p) for k, p in report['paths'].items()}
    native = read(A7/'config.json')
    runtime = Runtime(paths, native)
    required = {'opencood.models.point_pillar_intermediate', 'opencood.models.common_modules.pillar_vfe',
                'opencood.models.common_modules.att_bev_backbone', 'opencood.models.common_modules.self_attn'}
    if not required.issubset(runtime.module_audit()):
        raise ValueError('The registered official PFN/AttFuse modules are not active')
    return runtime, native


def train_data(runtime, report):
    from gspr_stage2_supervision_validation.labelled_training_dataset import build

    audit = Path(report['train_audit'])
    require(audit, report['train_audit_sha256'])
    labels = read(audit)
    train = Path(report['train'])
    require(train/'manifest.json', labels['manifest_sha256'])
    return build(runtime, train, stage2.train_manifest(train, False), labels, 'T1')

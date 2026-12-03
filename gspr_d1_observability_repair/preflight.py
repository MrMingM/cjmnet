"""Audit the old diagnosis before binding frozen input and P4c prediction receipts."""
from collections import Counter
from pathlib import Path

from gspr_stage2_supervision_validation.common import bound, seal

from .common import Archive, WEATHERS, checked, digest, location, protect, read, require, write

OLD_ARMS = ('zero','positive','at_least_3','sparse_1_20')


def audit_old(archive, mechanism=None):
    audit = {weather: {arm: Counter() for arm in OLD_ARMS} for weather in WEATHERS}
    if mechanism is not None and [r['frame'] for r in mechanism['frames']] != archive.frames:
        raise ValueError('Old D1 mechanism summary uses a different frame order')
    for i, key in enumerate(archive.frames):
        row = archive.frame(i,key)
        for w in WEATHERS:
            item = row['by_weather'][w]
            if mechanism is not None:
                reported = mechanism['frames'][i]['weather'][w]
                if any(reported[k] != item[k] for k in ('selection','trimmed')):
                    raise ValueError('Old D1 mechanism counts disagree with its frame receipts')
            for arm in OLD_ARMS:
                stats = item['selection'][arm]
                if stats['eligible'] != stats['restored']+stats['conflicts']:
                    raise ValueError('Old selection counters disagree')
                inferred = bool(stats['restored'])  # Original evaluate.py calls infer() iff take.any().
                same = item['arms'][arm]['matches'] == item['arms']['base']['matches']
                if not inferred and not same:
                    raise ValueError('Old no-inference frame deviates from baseline')
                audit[w][arm].update(**stats, actual_inference_frames=int(inferred), reused_baseline_frames=int(not inferred),
                                      same_fixed_matches_frames=int(same), trimmed_pillars=sum(item['trimmed'][arm]))
    return dict(frames=len(archive.frames), source_complete_sha256=archive.sha, weather=audit, mechanism_cross_checked=mechanism is not None,
                no_inference_confirmed=all(not x['actual_inference_frames'] for a in audit.values() for x in a.values()),
                inference_evidence='Original branch predicate restored>0, cross-checked with saved arm/baseline matches')


def run(old, out, code, resume):
    original = Archive(old/'pilot/D1')
    failure = audit_old(original,read(original.folder/'MECHANISM.json'))
    old_audit = out/'OLD_D1_FAILURE_AUDIT.json'
    write(old_audit, failure)
    historical = old/'preflight'
    if not checked(historical):
        raise ValueError('Old GEC preflight was not sealed')
    parent = read(historical/'PREFLIGHT.json')
    p4 = location('D1R_P4_ROOT', Path(parent['eval_folder']).parents[1])
    frozen = {k: Path(v) for k,v in parent['paths'].items()}
    protect(out, [p4, *frozen.values(), Path(parent['s1'])])
    trained = p4/'pilot/p4b_S1'
    if not checked(trained):
        raise ValueError('P4b frozen S1 is incomplete')
    training = read(trained/'TRAINING_LOSS_REPORT.json')
    weight = (trained/training['weight']).resolve()
    sha = training['weight_sha256']
    require(weight, sha)
    p4c = Archive(p4/'pilot/p4c_S1')
    if (training['variant'] != 'S1' or training['selected_epoch'] != 3 or training['lambda_used'] <= 0 or
            sha != parent['s1_sha256'] or p4c.request['weight'] != sha or p4c.request['model'] != 'S1' or
            p4c.frames != parent['frames'] or p4c.frames != original.frames or len(p4c.frames) != 180 or
            len(Counter(x[0] for x in p4c.frames)) != 6 or set(Counter(x[0] for x in p4c.frames).values()) != {30} or
            p4c.request['fixed'] != parent['fixed'] or original.request['checkpoint']['sha'] != sha or
            original.request['fixed'] != parent['fixed']):
        raise ValueError('Historical D1/P4c S1 or fixed validation scope differs')
    contract = dict(code=code, old_archive=original.sha, old_d1=str(original.folder), old_audit_sha256=digest(old_audit),
                    p4c_archive=p4c.sha, p4c=str(p4c.folder),
                    checkpoint=str(weight), weight_sha256=sha, paths=parent['paths'], fixed=parent['fixed'],
                    frames=p4c.frames, native=p4c.request['native'], state=p4c.request['state'], runtime=p4c.request['runtime'],
                    labels=p4c.request['labels'], old_preflight_sha256=digest(historical/'COMPLETE.json'))
    for name, value in contract['fixed'].items():
        require(frozen['audit']/name, value)
    folder = out/'preflight'
    key = bound(folder, contract, resume or (folder/'COMPLETE.json').is_file())
    if not checked(folder):
        write(folder/'PREFLIGHT.json', contract)
        seal(folder, key, ('PREFLIGHT.json',))
    print('PASS old D1 audit, frozen S1 and P4c input preflight', flush=True)
    return contract

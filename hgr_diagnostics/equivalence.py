"""Record numeric changes and enforce smoke-test detection equivalence."""
import numpy as np


def differences(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError("Compared inference outputs have different fields")
    results = {}
    for field, left in reference.items():
        right = candidate[field]
        if left is None or right is None:
            results[field] = dict(exact=left is right, same_layout=left is right,
                                  different=0 if left is right else None, max_abs=0. if left is right else None)
            continue
        if left.shape != right.shape or left.dtype != right.dtype:
            results[field] = dict(exact=False, same_layout=False, different=None, max_abs=None,
                                  reference_shape=list(left.shape), candidate_shape=list(right.shape))
            continue
        different = left != right
        count = int(different.sum())
        delta = np.abs(left[different].astype(np.float64) - right[different].astype(np.float64)) if count else ()
        results[field] = dict(exact=count == 0, same_layout=True, different=count,
                              max_abs=float(np.max(delta)) if count else 0.)
    return results


def acceptance_errors(comparisons, matches_equal, max_box_delta_m, max_score_delta):
    errors = []
    for stage in ("deterministic_repeat", "deterministic_observer"):
        bad = [field for field, result in comparisons[stage].items() if not result["exact"]]
        if bad:
            errors.append(f"{stage}: strict equality failed for {', '.join(bad)}")
    # This separate comparison measures the backend change against each original-mode replay.
    for stage in ("backend_first", "backend_second"):
        for field, maximum in (("boxes", max_box_delta_m), ("scores", max_score_delta)):
            result = comparisons[stage][field]
            if not result["same_layout"] or result["max_abs"] > maximum:
                errors.append(f"{stage}: original final {field} differ, limit={maximum:g}")
    if not matches_equal:
        errors.append("Fixed Clean target matches differ from original backend")
    return errors

import ast
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from gspr_stage2_supervision_validation.analyze import publish, reliability_effect
from gspr_stage2_supervision_validation.checkpoint_audit import check_config
from gspr_stage2_supervision_validation.common import HERE, REPO, bound, checked, digest, identity_file, protect, read, seal, settings, write
from gspr_stage2_supervision_validation.cross_dataset_adapter.readiness import declared_validate, sample_frames
from gspr_stage2_supervision_validation.labelled_training_dataset import labels_for_slots
from gspr_stage2_supervision_validation.point_metrics import collect, merge
from gspr_stage2_supervision_validation.frozen_diagnostics import run as frozen_run
from gspr_stage2_supervision_validation.preflight import audit_historical, historical
from gspr_stage2_supervision_validation.runner import cards_from_env, plan, schedule
from gspr_stage2_supervision_validation.source_label_audit import colour_tags, paired_semantics
from gspr_stage2_supervision_validation.training import initialization, verify_training_pair
from v2xr_official_repro.common import identity as archive_identity


class Scheduler(unittest.TestCase):
    def simulated(self, cards, failure=None):
        moment, events, active = [0], {}, {}

        def execute(job, card):
            gpu = [x[0] for x in active.values() if x[0] is not None]
            self.assertTrue(card is None or card not in gpu)
            events[job] = (moment[0], card)
            delay = 7 if job.startswith('p4a') else 5 if job.startswith('p4c') else 3 if job == 'source' else 1
            active[job] = (card, moment[0]+delay)

            def poll():
                if moment[0] < active[job][1]:
                    return None
                del active[job]
                return 7 if failure == job else 0

            return SimpleNamespace(pid=len(events), poll=poll)

        result = schedule(plan('all_ready'), cards, execute, lambda _: None, lambda _: moment.__setitem__(0, moment[0]+1))
        return events, result

    def test_four_cards_and_dependencies(self):
        events, result = self.simulated(['4', '5', '6', '7'])
        self.assertFalse(any(result.values()))
        self.assertEqual({events[x][0] for x in ('p4a_M0', 'p4a_M1', 'p4a_M2', 'source')}, {1})
        self.assertEqual(events['p4b_S0'], (4, '7'))
        self.assertGreaterEqual(events['p4b_S1'][0], 5)
        self.assertLess(abs(events['p4c_S0'][0]-events['p4c_S1'][0]), 5)
        self.assertLess(events['pair'][0], events['p4c_S0'][0])
        self.assertNotIn('p4b_F0', events)

    def test_single_card_and_source_failure_preserves_frozen_jobs(self):
        events, result = self.simulated(['4'], 'source')
        self.assertEqual(result['source'], 7)
        self.assertEqual(result['p4b_S0'], 125)
        self.assertEqual(result['p4c_S1'], 125)
        self.assertIn('p4a_M2', events)
        self.assertIn('p5_prepare', events)
        self.assertTrue(all(result[n] == 0 for n in ('p4a_M0', 'p4a_M1', 'p4a_M2')))

    def test_cli_targets_and_card_list(self):
        self.assertEqual(plan('p4b', 'both'), ['preflight', 'source', 'p4b_S0', 'p4b_S1', 'pair'])
        self.assertEqual(plan('p4b', 'F1'), ['preflight', 'source', 'p4b_F1'])
        with patch.dict(os.environ, {'GPU_LIST': '4,5,6,7'}, clear=True):
            self.assertEqual(cards_from_env(), ['4', '5', '6', '7'])
        with patch.dict(os.environ, {'GPU_LIST': '4,04'}, clear=True):
            with self.assertRaises(ValueError):
                cards_from_env()


class Labels(unittest.TestCase):
    def test_train_semantics_correlate_with_clear_coordinates(self):
        clean = np.asarray([[2, 0, 0, .9], [3, 0, 0, .5]], dtype=np.float32)
        fog = np.asarray([[2, 0, 0, .1], [17, 0, 0, .8]], dtype=np.float32)
        labels, levels = colour_tags(fog, np.asarray([0., .3]), 'fog')
        self.assertEqual((labels.tolist(), levels), ([1, 0], [0., .3]))
        scores = paired_semantics(clean, fog, labels, 10)
        self.assertEqual((scores['retained_exact_clean_xyz'], scores['added_exact_clean_xyz']), (1, 0))
        with self.assertRaises(ValueError):
            colour_tags(clean, np.asarray([0., .3]), 'clean')

    def test_same_value_conflicts_and_padding_are_unknown(self):
        points = np.asarray([[2, 0, 0, .9], [3, 0, 0, .5], [3, 0, 0, .5]], dtype=np.float32)
        slots = SimpleNamespace(ids=np.array([[1, 0, -1]]),
                                features={'voxel_features': np.asarray([[points[2], points[0], np.zeros(4)]], dtype=np.float32)})
        labels = labels_for_slots(np.asarray([1, 0, 1]), points, np.array([0, 1, 2]), slots)
        self.assertEqual(labels.tolist(), [[-1, 1, -1]])

    def test_metrics_check_validity_and_treat_each_class_as_positive(self):
        slots = SimpleNamespace(ids=np.array([[0, 1, -1], [2, -1, -1]]),
            features=dict(voxel_coords=np.array([[0, 0, 0], [0, 0, 1]]), voxel_num_points=np.array([2, 1]),
                          voxel_features=np.zeros((2, 3, 4))))
        sample = dict(slots=[slots], scans=[SimpleNamespace(matrix=np.eye(4))], source=[dict(slots=np.array([0, 1, -1]))])
        coordinates = np.array([[0, 0, 0, 0], [0, 0, 0, 1]])
        scores = np.array([[.9, .1, 0], [.5, 0, 0]])
        out = collect((coordinates, slots.ids >= 0, scores, scores), sample, {'point_histogram_bins': 10},
                      {'distance_m': [0, 20], 'point_counts': [0, 1, 3]})
        result = merge([out], 10)['all']
        self.assertEqual(result['slots'], 3)
        self.assertEqual(result['unknown'], 1)
        for k in ('added_positive', 'retained_positive'):
            self.assertEqual(result[k], dict(auroc=1., auprc=1.))
        self.assertEqual(result['added_suppressed_below_half'], 1.)
        self.assertEqual(result['retained_recall_at_half'], 1.)


class Contracts(unittest.TestCase):
    def test_supervision_package_imports_are_pinned(self):
        dependencies = read(HERE / 'SOURCE_SHA256.json')['dependencies']
        package = REPO / 'gspr_supervision'
        tree = ast.parse((package / '__init__.py').read_text(encoding='utf-8'))
        for item in tree.body:
            if isinstance(item, ast.ImportFrom) and item.level == 1:
                source = package / (item.module.replace('.', '/') + '.py')
                self.assertEqual(dependencies[source.relative_to(REPO).as_posix()], identity_file(source))

    def test_checkpoint_configuration_accepts_official_grid_arrays_and_names_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / 'config.yaml'
            config_path.write_bytes(b'checked YAML')
            row = {'config': str(config_path), 'config_sha256': digest(config_path)}
            config = dict(model={'args': {'use_modality': 'processed_lidar', 'point_pillar_scatter': {
                'grid_size': np.array([704, 200, 1], dtype=np.int64)}}}, preprocess={},
                postprocess={'anchors': [{'weights': np.array([1., 2.])}]}, fusion={}, loss={})
            read_yaml = SimpleNamespace(yaml_utils=SimpleNamespace(load_yaml=lambda _: deepcopy(config)))
            reference = SimpleNamespace(hypes=deepcopy(config))
            with patch.dict(sys.modules, {'opencood.hypes_yaml': read_yaml}):
                check_config(reference, row)
                grid = config['model']['args']['point_pillar_scatter']['grid_size']
                for change in (np.array([703, 200, 1], dtype=np.int64), grid.reshape(1, 3), grid.astype(np.int32)):
                    config['model']['args']['point_pillar_scatter']['grid_size'] = change
                    with self.assertRaisesRegex(ValueError, r'model\.args\.point_pillar_scatter\.grid_size$'):
                        check_config(reference, row)
                config['model']['args']['point_pillar_scatter']['grid_size'] = grid
                config['postprocess']['anchors'][0]['weights'][0] = 0.
                with self.assertRaisesRegex(ValueError, r'postprocess\.anchors\[0\]\.weights$'):
                    check_config(reference, row)

    def test_t1_read_permission_falls_back_but_hash_mismatch_stops(self):
        b0 = dict(status='present', weight='reviewed-b0')
        with patch('gspr_stage2_supervision_validation.preflight.historical',
                   side_effect=PermissionError(13, 'Permission denied', '/history/T1/D/selected.json')):
            t1 = audit_historical('M1', {}, {}, None)
        self.assertEqual(t1['status'], 'unreadable')
        self.assertEqual(t1['file'], '/history/T1/D/selected.json')
        preflight = {'models': {'M0': b0, 'M1': t1}}
        self.assertEqual(initialization(preflight), ('M0', b0))
        with patch('gspr_stage2_supervision_validation.preflight.historical', side_effect=ValueError('SHA-256 differs')):
            preflight['models']['M1'] = audit_historical('M1', {}, {}, None)
        self.assertEqual(preflight['models']['M1']['status'], 'invalid')
        with self.assertRaisesRegex(ValueError, 'SHA-256 differs'):
            initialization(preflight)

    def test_unreadable_history_seals_a_skip_without_a_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scope = root / 'smoke' / 'p4a_M1'
            inaccessible = dict(status='unreadable', reason='Permission denied', file='/history/T1/D/selected.json')
            frozen_run(None, scope, {}, None, None, {}, 'code', 'M1', 'smoke', False, 'p4a', inaccessible)
            self.assertEqual(read(scope / 'MISSING.json'), inaccessible)
            self.assertIsNotNone(checked(scope))
            publish(root, 'smoke')
            comparison = read(root / 'smoke/P4A_COMPARISON.json')
            self.assertEqual(comparison['models']['M1']['status'], 'unreadable_checkpoint')

    def test_historical_binding_uses_historical_contract_json_encoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'T1/D'
            folder.mkdir(parents=True)
            data = settings()
            cfg, ckpt = folder / 'config.yaml', folder / 'w.pth'
            cfg.write_bytes(b'architecture')
            ckpt.write_bytes(b'weights')
            data['models']['M1']['weight'] = digest(ckpt)
            contract = dict(variant='D', epochs=20, smoke_only=False, config_sha256=digest(cfg),
                settings={'e01': dict(recipe='T1', fractions=[3, 3, 1],
                                      draw_order=read(REPO / 'gspr_e01/settings.json')['draw_order']['T1'])},
                gspr_frozen_settings=read(REPO / 'v2xr_gspr_clean/settings.json'))
            write(folder / 'contract.json', dict(contract, identity=archive_identity(contract)))
            choose = dict(status='complete', epoch=19, candidate_count=20, weather_used=False,
                          training_contract_sha256=digest(folder / 'contract.json'), checkpoint=str(ckpt), checkpoint_sha256=digest(ckpt))
            write(folder / 'selected.json', dict(choose, identity=archive_identity(choose)))
            self.assertEqual(historical('M1', data, {}, root)['status'], 'present')
            ckpt.write_bytes(b'bad bytes')
            with self.assertRaises(ValueError):
                historical('M1', data, {}, root)

    def test_train_pair_requires_identical_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp) / tag for tag in ('S0', 'S1')]
            summary = dict(shared={'init': 'pinned', 'conditions': 'same'}, selected_epoch=1, lambda_used=0,
                           epochs=[dict(epoch=1, paired_loader_sha256='shared', counts={'retained': 10})])
            write(a / 'TRAINING_LOSS_REPORT.json', summary)
            write(b / 'TRAINING_LOSS_REPORT.json', dict(summary, lambda_used=.1))
            verify_training_pair(a, b)
            summary['epochs'][0]['paired_loader_sha256'] = 'different'
            write(b / 'TRAINING_LOSS_REPORT.json', dict(summary, lambda_used=.1))
            with self.assertRaises(ValueError):
                verify_training_pair(a, b)

    def test_output_isolation_and_sealed_partial_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous = root / 'p03'
            with self.assertRaises(ValueError):
                protect(previous / 'child', [previous])
            target = root / 'stage2'
            output = target / 'pilot' / 'source'
            contract = bound(output, {'scope': 'synthetic'}, False)
            write(output / 'TRAIN_SOURCE_LABEL_AUDIT.json', dict(status='rejected'))
            seal(output, contract, ('TRAIN_SOURCE_LABEL_AUDIT.json',))
            self.assertIsNotNone(checked(output))
            publish(target, 'pilot')
            self.assertEqual(read(target / 'pilot/RESEARCH_DECISION.json')['train_source'], 'rejected')
            self.assertEqual(read(target / 'pilot/SUPERVISION_CONTEXT_INTERACTION.json')['status'], 'pending')
            write(output / 'TRAIN_SOURCE_LABEL_AUDIT.json', dict(status='verified'))
            with self.assertRaises(ValueError):
                checked(output)

    def test_paired_reliability_reports_scene_improvement(self):
        def row(value):
            return dict(added_positive=dict(auroc=value, auprc=value), retained=7, added=1, slots=8, unknown=0)

        def model(value):
            return dict(all={'all': row(value)}, scenes={f'scene{i}': row(value) for i in range(6)})

        values = reliability_effect(model(.6), model(.7), dict(seed=3, scene_bootstrap_samples=8, scene_positive_fraction=.66))
        self.assertTrue(values['auroc']['positive'])

    def test_test_dataset_is_never_used_as_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pairs.json'
            path.write_text(json.dumps({'split': 'test', 'pairs': [{}]}), encoding='utf-8')
            with self.assertRaises(ValueError):
                declared_validate(path, Path(tmp))
        candidates = [dict(scene=str(i), timestamp=str(t)) for i in range(5) for t in range(80)]
        self.assertEqual(len(sample_frames(candidates, 250)), 250)


if __name__ == '__main__':
    unittest.main()

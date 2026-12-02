"""Only synthetic contract checks; no model, GPU or dataset is accessed."""
import inspect
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gspr_context_propagation_a7.common import digest
from gspr_context_propagation_a7_exploratory import run as entry


class ExploratoryFull(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pilot = self.root / 'original'
        self.out = self.root / 'exploratory'
        self.cfg = entry.read(entry.A7_SOURCE / 'config.json')
        self.plan = entry.both_weather_plan(self.cfg)
        self.evidence = dict(source='a7-source', config=self.cfg, data={'data': 'pin'},
                  model={'weight': 'pin'}, model_state='state', environment={'HIP': 'synthetic'},
                  official_modules={'model': 'pin'}, plan='official F frame-order AP')
        self.selected = [1, 5, 11]
        self.probes = {5}
        request = dict(mode='pilot', base=entry.identity(self.evidence), plan=self.plan,
                       frames=self.selected, probes=sorted(self.probes))
        self.contract = entry.identity(request)
        folder = self.pilot / 'pilot'
        entry.write(folder / 'CONTRACT.json', dict(id=self.contract, request=request))
        names = {'RESULT_INDEX.json', *entry.REPORTS}
        self.decision = dict(contract=self.contract, mode='pilot', by_weather={
            'fog': dict(eligible=False, full_experiments=[]), 'snow': dict(eligible=False, full_experiments=[])})
        for name in names:
            entry.write(folder / name, self.decision if name == 'RESEARCH_DECISION.json' else {})
        self.hashes = {name: digest(folder / name) for name in names}
        entry.write(folder / 'COMPLETE.json', dict(status='PASSED', contract=self.contract, outputs=self.hashes))
        self.paths = {name: str(self.root / 'inputs' / name) for name in entry.INPUTS}
        entry.write(self.pilot / 'PREFLIGHT_pilot.json', dict(status='PASSED', paths=self.paths,
                    evidence=self.evidence, base_id=request['base']))

    def test_both_negative_pilot_decisions_are_verified_without_modification(self):
        contract, complete, decision, _ = entry.verified_pilot(self.pilot)
        self.assertEqual(contract['id'], self.contract)
        self.assertEqual(complete['outputs'], self.hashes)
        self.assertEqual(decision, self.decision)
        decision_path = self.pilot / 'pilot/RESEARCH_DECISION.json'
        self.assertEqual(digest(decision_path), self.hashes['RESEARCH_DECISION.json'])
        entry.write(decision_path, dict(self.decision, mode='full'))
        with self.assertRaisesRegex(ValueError, 'SHA-256 differs'):
            entry.verified_pilot(self.pilot)

    def test_separate_output(self):
        entry.separate(self.out, [self.pilot])
        for result in (self.pilot, self.pilot / 'child', self.root):
            with self.subTest(result=result), self.assertRaisesRegex(ValueError, 'overlaps'):
                entry.separate(result, [self.pilot])

    def test_full_frame_range_and_controls_are_sent_to_native_runner(self):
        dataset = SimpleNamespace(keys=list(range(829)), pins=self.evidence['data'],
                                  choose=lambda: (self.selected, self.probes, [5]))
        runtime = SimpleNamespace(hypes={}, artifacts=self.evidence['model'], state=self.evidence['model_state'],
                    env=self.evidence['environment'], module_audit=lambda: self.evidence['official_modules'])
        with patch('gspr_context_propagation_a7.dataset_adapter.Dataset', return_value=dataset), \
                patch('gspr_context_propagation_a7.model_adapter.Runtime', return_value=runtime), \
                patch.object(entry, 'source_identity', return_value=self.evidence['source']), \
                patch.object(entry, 'verify_fixed'), patch.object(entry, 'scope') as native:
            entry.run(self.pilot, self.out, True)
        args = inspect.signature(entry.scope).bind(*native.call_args.args, **native.call_args.kwargs).arguments
        self.assertEqual(args['mode'], 'exploratory_full')
        self.assertEqual(args['bound']['output'], self.out)
        self.assertEqual(args['bound']['runtime'], Path(self.paths['runtime']))
        self.assertEqual(args['indices'], list(range(829)))
        self.assertEqual(args['probes'], set())
        self.assertTrue(args['resume'])
        self.assertEqual(args['pilot_sha'], self.hashes['RESEARCH_DECISION.json'])
        self.assertEqual(set(args['plan']), {'fog', 'snow'})
        for group in args['plan'].values():
            self.assertEqual(group, ['A0', 'A7a', 'A7b', 'A7c', 'A7d_20261201', 'A7d_20261202', 'A7d_20261203'])
        report = entry.read(self.out / 'EXPLORATORY_PROTOCOL.json')
        self.assertEqual(report['pilot_decision'], self.decision)
        self.assertEqual(report['frames'], 829)
        self.assertEqual(args['base']['exploratory_protocol'], entry.identity(report))


if __name__ == '__main__':
    unittest.main()

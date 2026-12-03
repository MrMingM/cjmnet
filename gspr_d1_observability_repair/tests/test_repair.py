"""Synthetic target identities, detector input integrity and baseline reuse evidence."""
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from gspr_context_propagation_a7.target_protection import Geometry, Slots

from gspr_joint_degradation_diagnostics.common import frame_scope

from gspr_d1_observability_repair.analyze import publish
from gspr_d1_observability_repair.common import Archive, HERE, R_ARMS, S_ARMS, read
from gspr_d1_observability_repair.identity_adapter import reconcile
from gspr_d1_observability_repair.interventions import edit
from gspr_d1_observability_repair.observability import annotate
from gspr_d1_observability_repair.preflight import OLD_ARMS, audit_old
from gspr_d1_observability_repair.protection_repair import Protection, footprint_mask
from gspr_d1_observability_repair.runner import pid_devices
from gspr_d1_observability_repair.spatial_degradation import spatial

CFG = read(HERE/'config.json')


def box(x=0.):
    return np.array([[x,0,0],[x+2,0,0],[x+2,1,0],[x,1,0],[x,0,1],[x+2,0,1],[x+2,1,1],[x,1,1]],dtype=float)


def geometry(boxes, protected=None):
    return Geometry(np.asarray(boxes if protected is None else protected).reshape(-1,8,3),
                    np.asarray(boxes).reshape(-1,8,3),[-2,-2,-1],[.4,.4,4],[32,24,1])


def protection(boxes, labels):
    fixed = [{'object_id':str(i)} for i in range(len(boxes))]
    original = [a[-1] for a in labels]+list(boxes)
    geo = geometry(boxes, original)
    ids, groups, unknown, decisions = reconcile(fixed, boxes, labels, CFG['identity'])
    return geo, Protection(geo,ids,boxes,groups,unknown,decisions,original), decisions


def slots(geo, points, ids, max_points=3):
    table = {}
    for j, xyz in enumerate(geo.address(points)):
        if ((xyz >= 0) & (xyz < geo.grid)).all():
            table.setdefault(tuple(xyz[::-1]), []).append(j)
    xyzi = np.zeros((len(table),max_points,4),dtype=np.float32)
    tags = np.full((len(table),max_points),-1,dtype=np.int64)
    for i, v in enumerate(table.values()):
        rows = v[:max_points]
        xyzi[i,:len(rows)], tags[i,:len(rows)] = points[rows], ids[rows]
    return Slots(dict(voxel_features=xyzi,voxel_coords=np.asarray(list(table)).reshape(-1,3),voxel_num_points=(tags>=0).sum(1)),tags)


def sample(geo, boxes, clouds, labels=None):
    data = dict(corners=np.asarray(boxes), scans=[], slots=[], source=[])
    for i, xyz in enumerate(clouds):
        points = np.asarray(xyz,dtype=np.float32).reshape(-1,4)
        ids = np.arange(len(points),dtype=np.int64)
        native = slots(geo,points,ids)
        source = np.zeros(len(points),dtype=int) if labels is None else np.asarray(labels[i])
        data['scans'].append(SimpleNamespace(points=points,raw=points,ids=ids,cav=str(i)))
        data['slots'].append(native)
        data['source'].append(dict(raw=source,physical=source,slots=source[native.ids[native.ids>=0]]))
    return annotate(data)


class IdentityTests(unittest.TestCase):
    def test_float_and_corner_permutation_remove_legacy_self_lock(self):
        b = box()
        geo, mask, matched = protection([b],[('0','a',b+1e-5),('0','b',b[[6,7,4,5,2,3,0,1]])])
        self.assertEqual(matched[0]['status'],'id')
        self.assertEqual(mask.legacy_count({0}),0)
        got, accepted, blocked = mask.select({0})
        self.assertEqual((accepted,blocked),([0],{}))
        self.assertTrue(np.array_equal(got,footprint_mask(geo,[b])))
        self.assertTrue(np.array_equal(got,geometry([b]).protected))

    def test_close_distinct_ids_remain_separate_and_overlap_remains_protected(self):
        b,c = box(),box(.20)
        _, masks, links = protection([b,c],[('0','a',b),('1','a',c)])
        self.assertEqual([r['target'] for r in links],['0','1'])
        self.assertEqual(masks.select({0})[2],{0:'overlaps_unselected_target'})
        self.assertEqual(masks.select({0,1})[1],[0,1])

    def test_unknown_and_unscored_stay_outside_valid_replacement(self):
        b,c,d = box(),box(.1),box(6.)
        _, masks, links = protection([b],[('0','a',b),('uncounted','a',c),('distant','a',d)])
        self.assertIn('claimed_by_other_yaml_id',{x['status'] for x in links})
        self.assertFalse(masks.select({0})[0].any())
        geo, masks, _ = protection([b],[('0','a',b),('distant','a',d)])
        self.assertFalse((masks.select({0})[0] & footprint_mask(geo,[d])).any())


class InputTests(unittest.TestCase):
    def test_empty_is_byte_identical_and_legal_donor_changes_real_slots(self):
        b = box()
        geo = geometry([b])
        w = sample(geo,[b],[[[.10,.1,.5,.2],[.11,.1,-.2,.4],[3.,0.,.5,.5]]])
        c = sample(geo,[b],[[[.12,.1,.6,.8],[.13,.1,.5,.9],[.11,.1,-.2,.6]]])
        ds = SimpleNamespace(pre=SimpleNamespace(max_voxels=2),tracer=None)
        original = w[0]['slot']
        with patch('gspr_d1_observability_repair.interventions.native_slots',side_effect=lambda _,__,p,i: slots(geo,p,i)):
            untouched, audit, _ = edit(ds,geo,c,w,[np.zeros_like(geo.protected)],[])
            self.assertIs(untouched[0],original)
            self.assertFalse(audit[0]['input_changed'])
            cell = tuple(geo.address(np.array([[.12,.1,.6,.8]]))[0,1::-1])
            result, audit, packed = edit(ds,geo,c,w,[geo.protected],[0],[{cell:{0}}])
        self.assertTrue(audit[0]['input_changed'] and audit[0]['raw_changed'])
        self.assertEqual(audit[0]['restored_effective_points'],2)
        self.assertEqual(audit[0]['outside_target_box_points'],{'added':0,'removed':0})
        back = w[0]['scan'].points[1]
        self.assertTrue(np.any(np.all(result[0].features['voxel_features'][result[0].ids>=0] == back,axis=1)))
        self.assertTrue(np.any(np.all(packed[0][0] == back,axis=1)))

    def test_spatial_masks_disjoint_and_peer_support_proven_from_slots(self):
        b = box()
        geo = geometry([b])
        a = [.11,.11,.5,.3]
        other = [.13,.11,.5,.4]
        missing = [.64,.12,.5,.4]
        clear = sample(geo,[b],[[a,other,missing],[missing]])
        weather = sample(geo,[b],[[a],[missing]])
        obs = [dict(id='0',effective_retained=2,distance_m=1.,vehicles=[{'effective_points':1,'effective_added':0,'effective_unknown':0}]*2)]
        stats, masks, _ = spatial(clear,weather,geo,[b],obs,{0},geo.protected,set(),.7,[geo.protected])
        self.assertEqual([int(m.sum()) for m in masks['S1']],[1,0])
        self.assertEqual([int(m.sum()) for m in masks['S2']],[1,0])
        self.assertTrue(np.array_equal(masks['S1'][0] | masks['S2'][0],masks['S3'][0]))
        self.assertFalse((masks['S1'][0] & masks['S2'][0]).any())
        self.assertEqual(stats['targets'][0]['pillar_counts']['S3_ego_missing_peer_supported'],1)

    def test_old_zero_predictions_distinguish_no_inference(self):
        def frame(*_):
            old = dict(selection={n:dict(eligible=3,restored=0,conflicts=3) for n in OLD_ARMS},
                       arms={n:dict(matches={}) for n in ('base',*OLD_ARMS)},trimmed={n:[0,0] for n in OLD_ARMS})
            return dict(by_weather=dict(fog=old,snow=old))
        audit = audit_old(SimpleNamespace(frames=[('one','a')],frame=frame,sha='archive'))
        self.assertTrue(audit['no_inference_confirmed'])
        self.assertEqual(audit['weather']['fog']['positive']['conflicts'],3)
        self.assertEqual(audit['weather']['fog']['positive']['reused_baseline_frames'],1)

        cached = frame()
        cached['by_weather']['fog']['selection']['positive'] = dict(eligible=3,restored=1,conflicts=2)
        self.assertFalse(audit_old(SimpleNamespace(frames=[('one','a')],frame=lambda *_: cached,sha='archive'))['no_inference_confirmed'])

    def test_gpu_ownership_reports_other_physical_cards_separately(self):
        self.assertEqual(pid_devices("\nPID: 929\n HCU Index: ['5', '6']\nPID: 930\n HCU Index: [4]\n"),{929:{5,6},930:{4}})
        self.assertEqual(pid_devices('PID 125 is using 2 DRM device(s):\n 5, 6\nPID 126 is using 0 DRM device(s)\n===='),{125:{5,6},126:set()})
        self.assertEqual(pid_devices('No KFD PIDs currently running'),{})
        self.assertRaises(RuntimeError,pid_devices,'PID 125 is using 2 DRM device(s):\n 4\n====')


class ReportTests(unittest.TestCase):
    def test_sealed_report_and_resume_keep_unapplied_groups_invalid(self):
        truth = dict(gt=1,tp=[1],fp=[0],score=[.7],pairs=[{'object_id':'0'}])
        baseline = dict(matches={q:truth for q in ('0.3','0.5','0.7')},timing_s={'forward':.01})
        block = dict(eligible=1,accepted=0,per_vehicle=[],raw_changed=False,input_changed=False,effective_content_changed=False,
                     inference_executed=False,shared_prediction_cache=False,reused_baseline=True,prediction_changed=False)
        weather = dict(arms={n:baseline for n in (*R_ARMS,*S_ARMS,'V4_history')},
                       interventions={n:block for n in (*R_ARMS[1:],*S_ARMS[1:])},
                       observations=[dict(id='0',effective_retained=0,stratum='0',distance_m=3.,vehicles=[{}])],
                       parity={},spatial=dict(targets=[],ambiguous_sensor_columns=0))
        key = ('scene','001')
        row = dict(frame=list(key),identity=[],target_ids=['0'],weather=dict(fog=weather,snow=weather))
        def score(matches, _):
            n = len(matches)
            return dict(ap=1.,GT=n,TP=n,FP=0,FN=0)
        with TemporaryDirectory() as path, patch('gspr_context_propagation_a7.evaluate.ap_stats', side_effect=score):
            stage = Path(path)
            publish_report = lambda rows: publish(stage,rows,CFG,{'no_inference_confirmed':True})
            frame_scope(stage,{'frames':[list(key)]},[key],lambda _: {'raw':'hash'},lambda *_: row,publish_report,lambda:None,False)
            result = Archive(stage)
            self.assertEqual(result.frame(0,key)['frame'],list(key))
            with self.assertRaisesRegex(ValueError,'asset receipt damaged'):
                result.frame(0,key,{'raw':'different'})
            metrics = read(stage/'D1_OBSERVABILITY_REPORT.json')['metrics']['snow']
            self.assertIsNone(metrics['comparisons']['S2']['pooled_pp'])
            self.assertEqual(metrics['status']['S2'],'no_effective_content_change')
            frame_scope(stage,{'frames':[list(key)]},[key],lambda _: {'raw':'hash'},self.fail,publish_report,lambda:None,True)


if __name__ == '__main__':
    unittest.main()

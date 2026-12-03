import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rm65_collect.config import default_config
from rm65_collect.control import AdmittanceController, SafetyFault
from rm65_collect.geometry import WrenchCompensator, integrate_pose, pose_error
from rm65_collect.offline import align_episode
from rm65_collect.recording import write_json
from rm65_collect.runtime import observation
from rm65_collect.timing import SampleBuffer, pose_at


class FixedReferenceTests(unittest.TestCase):
    def setUp(self):
        self.config=default_config()
        self.origin=np.array([0,0,0,1,0,0,0.0])
        self.core=AdmittanceController(self.config,self.origin)
        self.core.step(self.origin,np.zeros(6),np.zeros(6),.02,True)

    def test_push_beyond_lead_does_not_move_nominal_anchor(self):
        for distance in (.012,.015,.012):
            actual=self.origin.copy()
            actual[0]=distance
            result=self.core.step(actual,np.zeros(6),np.zeros(6),.02,True)
            np.testing.assert_array_equal(result['reference'],self.origin)
            self.assertAlmostEqual(result['effective_reference'][0],distance-.008)
            self.assertIn('reference_clipped',result['flags'])
            self.assertLess(result['velocity'][0],0)

    def test_angular_anchor_is_preserved_when_execution_reference_is_clipped(self):
        actual=integrate_pose(self.origin,[0,0,0,0,0,1],.10)
        result=self.core.step(actual,np.zeros(6),np.zeros(6),.02,True)
        np.testing.assert_array_equal(result['reference'],self.origin)
        self.assertAlmostEqual(np.linalg.norm(pose_error(result['effective_reference'],actual)[3:]),.06)
        self.assertAlmostEqual(np.linalg.norm(pose_error(result['effective_reference'],self.origin)[3:]),.04)

    def test_continued_operator_push_into_blocked_robot_is_frozen(self):
        flags=set()
        for _ in range(100):
            result=self.core.step(self.origin,np.zeros(6),[.01,0,0,0,0,0],.02,True)
            flags.update(result['flags'])
            self.assertLessEqual(result['reference'][0],.008+1e-12)
        self.assertIn('reference_advance_blocked',flags)

    def test_operator_can_reduce_excessive_lead_without_automatic_anchor_drift(self):
        actual=self.origin.copy()
        actual[0]=.012
        result=self.core.step(actual,np.zeros(6),[-.01,0,0,0,0,0],.02,True)
        self.assertAlmostEqual(result['reference'][0],0)
        result=self.core.step(actual,np.zeros(6),[.01,0,0,0,0,0],.02,True)
        self.assertAlmostEqual(result['reference'][0],.0002)
        held=self.core.step(actual,np.zeros(6),np.zeros(6),.02,True)
        np.testing.assert_array_equal(held['reference'],result['reference'])

    def test_release_returns_to_original_anchor_in_finite_bandwidth_simulation(self):
        actual=self.origin.copy()
        actual[0]=.012
        velocity=np.zeros(6)
        clipped=False
        for _ in range(400):
            result=self.core.step(actual,np.zeros(6),np.zeros(6),.02,True)
            clipped |= 'reference_clipped' in result['flags']
            np.testing.assert_array_equal(result['reference'],self.origin)
            velocity += (result['velocity']-velocity)*(.02/.06)
            actual=integrate_pose(actual,velocity,.02)
        self.assertTrue(clipped)
        self.assertLess(abs(actual[0]),.0001)

    def test_default_damping_is_moderately_underdamped_on_all_axes(self):
        c=self.config['controller']
        ratios=np.asarray(c['damping'])/(2*np.sqrt(np.asarray(c['mass'])*np.asarray(c['stiffness'])))
        np.testing.assert_allclose(ratios,.8,atol=1e-6)


class HistoricalPairingTests(unittest.TestCase):
    NOW=2_000_000_000

    def buffers(self,robot_ages_ms,hex_ages_ms):
        config=default_config()
        comp=WrenchCompensator(config['frames'],{'G_w':[0,0,-9],'B':[0,0,9],
                                               'r':[0,0,.06],'T_bias':[0,0,0]})
        poses,forces=SampleBuffer(),SampleBuffer()
        for index,age in enumerate(robot_ages_ms):
            stamp=self.NOW-round(age*1e6)
            poses.append({'t_ns':stamp,'rx_ns':stamp,'seq':index,'pose':[0,0,0,1,0,0,0]})
        for index,age in enumerate(hex_ages_ms):
            stamp=self.NOW-round(age*1e6)
            forces.append({'t_ns':stamp,'rx_ns':stamp,'seq':index,'raw_wrench':[0]*6})
        return config,poses,forces,comp

    def test_replays_robot_lag_with_a_close_historical_force_sample(self):
        config,poses,forces,comp=self.buffers([54.755,44.755,34.755],[42.728,32.728,22.728,12.728,2.728])
        pose,force,wrench,timing=observation(self.NOW,config,poses,forces,comp)
        self.assertEqual(timing['time_alignment_mode'],'history_matched')
        self.assertAlmostEqual(timing['latest_pose_force_skew_ms'],32.027)
        self.assertAlmostEqual(timing['pose_force_skew_ms'],2.027)
        self.assertEqual(pose['t_ns'],poses.latest()['t_ns'])
        self.assertAlmostEqual(timing['hex_alignment_delay_ms'],30)
        self.assertLess(timing['hex_age_ms'],50)

    def test_reverse_lag_uses_robot_history_without_retiming_samples(self):
        config,poses,forces,comp=self.buffers([43,33,23,13,3],[55,45,35])
        pose,force,wrench,timing=observation(self.NOW,config,poses,forces,comp)
        self.assertEqual(timing['time_alignment_mode'],'history_matched')
        self.assertEqual(pose['t_ns'],self.NOW-33_000_000)
        self.assertEqual(force['t_ns'],self.NOW-35_000_000)

    def test_no_history_still_fails_skew_gate(self):
        config,poses,forces,comp=self.buffers([40],[1])
        with self.assertRaisesRegex(SafetyFault,'pose_force_time_skew'):
            observation(self.NOW,config,poses,forces,comp)

    def test_selected_history_cannot_exceed_force_age_limit(self):
        config,poses,forces,comp=self.buffers([55],[56,2])
        with self.assertRaisesRegex(SafetyFault,'hex_stale_or_future_timestamp'):
            observation(self.NOW,config,poses,forces,comp)

    def test_matching_cannot_hide_a_future_latest_packet(self):
        config,poses,forces,comp=self.buffers([35],[35,-5])
        with self.assertRaisesRegex(SafetyFault,'hex_stale_or_future_timestamp'):
            observation(self.NOW,config,poses,forces,comp)

    def test_matching_cannot_hide_a_genuinely_stale_robot_stream(self):
        config,poses,forces,comp=self.buffers([70],[71,1])
        with self.assertRaisesRegex(SafetyFault,'robot_stale_or_future_timestamp'):
            observation(self.NOW,config,poses,forces,comp)

    def test_fast_pose_lookup_matches_the_full_history_algorithm(self):
        buffer=SampleBuffer()
        for i in range(100):
            buffer.append({'t_ns':i*10_000_000,'pose':[i*.001,0,0,1,0,0,0]})
        snapshot=buffer.snapshot()
        for target in (-5_000_000,0,5_000_000,313_000_000,990_000_000,1_010_000_000):
            for nearest in (True,False):
                expected=pose_at(snapshot,target,30_000_000,nearest)
                actual=buffer.pose_at(target,30_000_000,nearest)
                if expected is None:
                    self.assertIsNone(actual)
                else:
                    np.testing.assert_allclose(actual[0],expected[0],atol=1e-12)
                    self.assertEqual(actual[1],expected[1])


class ReferenceDatasetTests(unittest.TestCase):
    def write_episode(self,root,legacy=False,omit_effective=False):
        config=default_config()
        if legacy:
            config['controller'].pop('reference_policy')
        write_json(root/'metadata.json',{'mode':'simulation','complete':True,'config':config,
                   'calibration':{'G_w':[0,0,-9],'B':[0,0,9],'r':[0,0,.06],'T_bias':[0,0,0]}})
        streams={name:[] for name in ('robot','hex','control')}
        for i in range(20):
            stamp=1_000_000_000+i*20_000_000
            streams['robot'].append({'t_ns':stamp,'rx_ns':stamp,'pose':[0,0,0,1,0,0,0]})
            streams['hex'].append({'t_ns':stamp,'rx_ns':stamp,'status':0,'raw_wrench':[0]*6})
            row={'t_ns':stamp,'reference':[0,0,0,1,0,0,0],'effective_reference':[.004,0,0,1,0,0,0],
                 'velocity':[0]*6,'active':True,'segment':1,'flags':['reference_clipped'],'command_ret':0}
            if legacy or omit_effective:
                row.pop('effective_reference')
            streams['control'].append(row)
        for name,rows in streams.items():
            (root/(name+'.jsonl')).write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')

    def test_nominal_and_effective_arrays_remain_distinct_and_clipped_rows_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            self.write_episode(root)
            path,report=align_episode(root)
            with np.load(path) as arrays:
                np.testing.assert_allclose(arrays['reference_pose'][:,0],0)
                np.testing.assert_allclose(arrays['effective_reference_pose'][:,0],.004)
                self.assertFalse(arrays['valid'].any())

    def test_legacy_episode_keeps_its_original_reference_semantics(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            self.write_episode(root,legacy=True)
            path,report=align_episode(root)
            self.assertEqual(report['reference_policy'],'legacy_effective_reference')
            with np.load(path) as arrays:
                np.testing.assert_array_equal(arrays['reference_pose'],arrays['effective_reference_pose'])

    def test_new_episode_missing_execution_reference_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            self.write_episode(root,omit_effective=True)
            with self.assertRaisesRegex(ValueError,'requires effective_reference'):
                align_episode(root)

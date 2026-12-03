import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rm65_collect.config import default_config
from rm65_collect.control import SafetyFault
from rm65_collect.recording import write_json
from rm65_collect.runtime import observation
from rm65_collect.timing import SampleBuffer
from tools.analyze_compliance import analyze


class ComplianceDiagnosticTests(unittest.TestCase):
    def buffers(self, robot_time, force_time):
        poses, forces = SampleBuffer(), SampleBuffer()
        poses.append({'t_ns':robot_time,'rx_ns':robot_time,'seq':7,'pose':[0,0,0,1,0,0,0]})
        forces.append({'t_ns':force_time,'rx_ns':force_time,'seq':8,'raw_wrench':[0]*6})
        return poses, forces

    def test_skew_failure_reports_both_source_times_ages_and_sequences(self):
        poses, forces = self.buffers(1_960_000_000,1_999_000_000)
        with self.assertRaisesRegex(SafetyFault,'pose_force_time_skew') as caught:
            observation(2_000_000_000,default_config(),poses,forces,None)
        reason=str(caught.exception)
        for expected in ('skew_ms=39.000','limit_ms=30.0','robot_age_ms=40.000',
                         'hex_age_ms=1.000','robot_sample_ns=1960000000',
                         'hex_sample_ns=1999000000','robot_seq=7','hex_seq=8'):
            self.assertIn(expected,reason)

    def test_paired_snapshot_preserves_timestamps_and_is_not_a_live_dict_alias(self):
        poses,forces=self.buffers(100,110)
        pose,force=poses.latest_pair(forces)
        pose['t_ns']=999
        force['seq']=999
        self.assertEqual(poses.latest()['t_ns'],100)
        self.assertEqual(forces.latest()['seq'],8)
        with self.assertRaises(ValueError):
            poses.latest_pair(poses)

    def test_report_detects_reference_movement_during_zero_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            write_json(root/'metadata.json',{'complete':True,'config':default_config(),'reason':'pose_force_time_skew'})
            rows=[]
            for index in range(3):
                rows.append({'t_ns':index*20_000_000,'active':True,'segment':1,'nominal_twist':[0]*6,
                             'reference':[index*.001,0,0,1,0,0,0],'flags':['reference_clipped'],
                             'wrench':[2,0,0,0,0,0]})
            (root/'control.jsonl').write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')
            result=analyze(root)
            self.assertEqual(result['quiet_reference_clipped_rows'],3)
            self.assertAlmostEqual(result['max_quiet_reference_step_mm'],1)
            self.assertEqual(result['max_control_force_N'],2)
            self.assertAlmostEqual(result['ideal_unlimited_fixed_reference_dynamics'][0]['damping_ratio'],.8,places=6)

    def test_report_rejects_an_episode_still_being_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            write_json(root/'metadata.json',{'complete':False})
            with self.assertRaisesRegex(ValueError,'still open or incomplete'):
                analyze(root)

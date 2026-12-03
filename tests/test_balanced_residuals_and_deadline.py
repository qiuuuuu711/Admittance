import copy
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock,patch

import numpy as np

from rm65_collect.config import default_config,load_config
from rm65_collect.control import AdmittanceController,SafetyFault
from rm65_collect.geometry import integrate_pose
from rm65_collect.recording import write_json
from rm65_collect.runtime import collect,enforce_command_freshness,enforce_control_budget
from tools.check_free_space_residuals import analyze

ROOT=Path(__file__).resolve().parents[1]


class BalancedProfileTests(unittest.TestCase):
    def setUp(self):
        self.config=load_config(ROOT/'configs/collection_balanced.json')
        self.pose=np.array([0,0,0,1,0,0,0.0])

    def test_historical_design_ratio_and_current_braking_margins_are_consistent(self):
        c,s=self.config['controller'],self.config['safety']
        # The live JSON is operator-tunable; verify the original design using
        # its immutable report rather than forcing later contact tuning to 0.8.
        design=json.loads((ROOT/'verification/residual_tuning_20261202.json').read_text(encoding='utf-8'))['recommended_controller']
        ratio=np.array(design['damping'])/(2*np.sqrt(np.array(design['mass'])*np.array(design['stiffness'])))
        np.testing.assert_allclose(ratio,.8,atol=1e-6)
        for speed,accel,margin in ((c['speed_m_s'],c['accel_m_s2'],s['workspace_soft_margin_m']),
                                  (c['speed_rad_s'],c['accel_rad_s2'],s['workspace_rotation_soft_margin_rad'])):
            # A conditional kinematic check, not a measured physical stop bound.
            budget=speed*speed/(2*accel)+speed*(s['max_robot_age_s']+1/c['rate_hz'])
            self.assertLess(budget,margin)

    def test_dead_zone_suppresses_small_touch_without_modifying_the_input(self):
        core=AdmittanceController(self.config,self.pose)
        wrench=np.array([1,.5,.7,.03,.04,.08])
        original=wrench.copy()
        result=core.step(self.pose,wrench,np.zeros(6),.02,True)
        np.testing.assert_array_equal(result['controlled_wrench'],np.zeros(6))
        np.testing.assert_array_equal(result['velocity'],np.zeros(6))
        np.testing.assert_array_equal(wrench,original)

    def test_dead_zone_never_suppresses_the_spring_return(self):
        core=AdmittanceController(self.config,self.pose)
        core.step(self.pose,np.zeros(6),np.zeros(6),.02,True)
        core.reference[0]=.002
        result=core.step(self.pose,[.1,0,0,0,0,0],np.zeros(6),.02,True)
        self.assertGreater(result['velocity'][0],0)
        self.assertAlmostEqual(result['elastic_wrench'][0],2)
        self.assertEqual(result['controlled_wrench'][0],0)

    def return_time(self,config):
        core=AdmittanceController(config,self.pose)
        core.step(self.pose,np.zeros(6),np.zeros(6),.02,True)
        actual=self.pose.copy()
        actual[0]=.01
        velocity=np.zeros(6)
        history=[actual.copy(),actual.copy()]
        quiet=0
        for i in range(300):
            result=core.step(history[-2],np.zeros(6),np.zeros(6),.02,True)
            velocity+=(result['velocity']-velocity)*(.02/.04)
            actual=integrate_pose(actual,velocity,.02)
            history.append(actual.copy())
            quiet=quiet+1 if abs(actual[0])<.0005 and abs(velocity[0])<.001 else 0
            if quiet>=5:
                return (i+1)*.02
        self.fail('Synthetic return did not settle')

    def test_recommended_return_is_faster_with_finite_bandwidth_and_feedback_delay(self):
        old=copy.deepcopy(self.config)
        old['controller'].update(mass=[5,5,2,.08,.08,.08],damping=[113.137085]*3+[.783837]*3,
                                 speed_m_s=.015,speed_rad_s=.08,accel_m_s2=.05,accel_rad_s2=.3)
        faster=self.return_time(self.config)
        previous=self.return_time(old)
        self.assertLess(faster,previous)
        self.assertLess(faster,1.5)


class DeadlineTests(unittest.TestCase):
    def test_deadline_message_names_interval_or_computation_phase(self):
        for phase in ('loop_interval','pre_send','post_send'):
            with self.subTest(phase=phase),self.assertRaisesRegex(SafetyFault,f'phase={phase} elapsed_ms=100.000'):
                enforce_control_budget(.1,.06,phase)
        enforce_control_budget(.02,.06,'loop_interval')

    def test_command_cannot_use_inputs_which_expired_during_computation(self):
        safety=default_config()['safety']
        with self.assertRaisesRegex(SafetyFault,'command_inputs_expired'):
            enforce_command_freshness(1_060_000_000,1_010_000_000,1_000_000_000,safety)
        enforce_command_freshness(1_030_000_000,1_010_000_000,1_000_000_000,safety)

    def test_late_computation_never_sends_and_restores_thread_switch_interval(self):
        with tempfile.TemporaryDirectory() as directory:
            config=default_config()
            config['_config_dir']=directory
            config['frames']['verified']=config['calibration']['verified']=True
            config['gripper']['fixed_state_confirmed']=True
            config['robot'].update(udp_destination_ip='127.0.0.1',expected_tool_name='tcp',expected_work_name='Base')
            config['safety']['startup_quiet_s']=.001
            write_json(Path(directory)/config['calibration']['file'],
                       {'G_w':[0,0,-9],'B':[0,0,9],'r':[0,0,.06],'T_bias':[0,0,0]})
            class Clock:
                seconds=10.0
                def monotonic(self): return self.seconds
                def perf_counter_ns(self): return round(self.seconds*1e9)
                def sleep(self,value): self.seconds+=value
            clock=Clock()
            robot,sensor,mouse,watchdog,core=[MagicMock() for _ in range(5)]
            robot.motion_initialized=False
            robot.metadata={'run_mode':{'return':0,'mode':1}}
            robot.poses.velocity.return_value=np.zeros(6)
            robot.initialize_motion.side_effect=lambda:setattr(robot,'motion_initialized',True)
            def stop():
                robot.motion_initialized=False
                return 0
            robot.stop.side_effect=stop
            watchdog.fault=threading.Event()
            mouse.read.return_value=(np.zeros(6),True,1)
            mouse.control_state.return_value={'speed_scale':1,'enabled':True}
            pose=[0,0,0,1,0,0,0]
            core.origin=np.array(pose)
            def step(*args):
                clock.seconds+=.061
                return {'reference':pose,'effective_reference':pose,'requested_reference':pose,
                        'velocity':np.array([.001,0,0,0,0,0]),'active':True,'segment':1,'flags':[]}
            core.step.side_effect=step
            def observe(now,*args):
                return ({'pose':pose,'joint_enabled':[True]*6,'arm_status':0 if not robot.motion_initialized else 17,
                         't_ns':now,'rx_ns':now},
                        {'t_ns':now,'rx_ns':now,'seq':1,'raw_wrench':[0]*6},np.zeros(6),{'pose_force_skew_ms':0})
            original=sys.getswitchinterval()
            with patch('rm65_collect.devices.RealMan',return_value=robot), \
                 patch('rm65_collect.devices.HexReceiver',return_value=sensor), \
                 patch('rm65_collect.devices.SpaceMouse',return_value=mouse), \
                 patch('rm65_collect.watchdog.ProcessWatchdog',return_value=watchdog), \
                 patch('rm65_collect.runtime.AdmittanceController',return_value=core), \
                 patch('rm65_collect.runtime.wait_velocity_ready',return_value={'pose':pose}), \
                 patch('rm65_collect.runtime.observation',observe),patch('rm65_collect.runtime.time',clock), \
                 patch('rm65_collect.runtime.terminal_key',return_value=None),patch('builtins.print'):
                path,outcome,reason=collect(config,Path(directory)/'episodes',10,True,quiet_status=True)
            self.assertEqual(outcome,'fault')
            self.assertIn('phase=pre_send',reason)
            robot.send.assert_not_called()
            robot.stop.assert_called_once()
            self.assertAlmostEqual(sys.getswitchinterval(),original)
            metadata=json.loads((path/'metadata.json').read_text())
            self.assertAlmostEqual(metadata['last_loop_timing']['control_ms'],61)


class ResidualReportTests(unittest.TestCase):
    def make_episode(self,root,only_moving=False):
        write_json(root/'metadata.json',{'complete':True})
        rows=[]
        for i in range(150):
            moving=only_moving or 50<=i<100
            rows.append({'t_ns':1_000_000_000+i*20_000_000,
                         'measured_twist':[.005 if moving else 0,0,0,0,0,0],
                         'wrench':[3 if moving else .3,0,0,0,0,.02]})
        (root/'control.jsonl').write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')

    def test_contact_data_cannot_be_silently_labelled_as_noise(self):
        with self.assertRaisesRegex(ValueError,'mixed contact data are not noise'):
            analyze('unused',False)

    def test_static_and_moving_residuals_are_reported_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            self.make_episode(root)
            result=analyze(root,True)
            self.assertAlmostEqual(result['static']['abs_p99'][0],.3)
            self.assertAlmostEqual(result['moving']['abs_p99'][0],3)
            self.assertLess(result['suggested_deadband_static_p99_plus_margin'][0],1)
            self.assertGreater(result['settling_rows_excluded_from_static'],0)

    def test_no_quiet_data_produces_no_deadband_recommendation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            self.make_episode(root,True)
            self.assertIsNone(analyze(root,True)['suggested_deadband_static_p99_plus_margin'])

"""Grip-site frame regression checks; run in the RoboCasa client environment."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation


class RoboCasaSiteFrameTests(unittest.TestCase):
    def test_observed_orientation_matches_grip_site_not_legacy_hand(self):
        import threading
        from enpire.env.forge.cap.env.robocasa.env import RoboCasaEnv
        env=RoboCasaEnv.__new__(RoboCasaEnv);env._profile=None;env._lock=threading.Lock()
        env._obs={'robot0_joint_pos':np.zeros(7),'robot0_gripper_qpos':np.array([.02,-.02]),
                  'robot0_eef_pos':np.zeros(3),'robot0_eef_quat':np.array([0,0,0,1.]),
                  'robot0_eef_quat_site':Rotation.from_euler('z',90,degrees=True).as_quat()}
        np.testing.assert_allclose(env.get_arm_observation('right')['ee_quat'],env._obs['robot0_eef_quat_site'])

    def test_controller_error_uses_the_same_site_frame_as_targets(self):
        import threading
        from enpire.env.forge.cap.env.robocasa.env import RoboCasaEnv
        env=RoboCasaEnv.__new__(RoboCasaEnv);env._profile=None;env._lock=threading.Lock()
        env._obs={'robot0_eef_pos':np.zeros(3),'robot0_eef_quat_site':np.array([0,0,0,1.]),
                  'robot0_eef_quat':Rotation.from_euler('z',90,degrees=True).as_quat(),
                  'robot0_base_quat':np.array([0,0,0,1.])}
        env._action_dim=6;env._action_splits={'right':(0,6)};env._osc_pos_max=.05;env._osc_ori_max=.5
        env.compute_eef_action('right',np.zeros(3),np.array([0,0,0,1.]))
        np.testing.assert_allclose(env._pending_eef_action,np.zeros(6),atol=1e-12)

    def test_failed_world_refresh_prevents_planning(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from enpire.env.forge.cap.env.robocasa import skills
        env=SimpleNamespace(get_arm_observation=lambda side: {'joint_pos':np.zeros(7),'ee_quat':np.array([0,0,0,1.])},
                            get_base_pose=lambda: {'base_pos':np.zeros(3),'base_quat':np.array([0,0,0,1.])},
                            get_collision_geoms=lambda **kw: {})
        planner=SimpleNamespace(update_world_from_geoms=Mock(side_effect=RuntimeError('invalid collision surface')),
                                plan_to_pose=Mock())
        with patch('enpire.env.forge.experimental.portal_motion_planner.PortalMotionPlanner',return_value=planner):
            result=skills.make_namespace(env,curobo_port=9400)['freespace_move']([0,0,1],[0,0,0,1],side='right')
        self.assertEqual(result.status,'Error')
        self.assertIn('invalid collision surface',result.reason)
        planner.plan_to_pose.assert_not_called()


if __name__ == '__main__':
    unittest.main()

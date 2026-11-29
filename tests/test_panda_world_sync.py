"""Regression checks for simulator-owned Panda collision worlds (no GPU needed)."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from curobo.geom.types import WorldConfig
from enpire.env.forge.experimental.motion_planner_curobo_panda import PandaMotionPlannerCurobo


class PandaWorldSyncTests(unittest.TestCase):
    def setUp(self):
        self.planner = PandaMotionPlannerCurobo.__new__(PandaMotionPlannerCurobo)
        self.planner._WorldConfig = WorldConfig
        self.calls = []
        self.worlds = []
        self.planner._motion_gen = SimpleNamespace(
            clear_world_cache=lambda: self.calls.append('clear'),
            update_world=lambda world: (self.calls.append('update'), self.worlds.append(world)),
        )
        self.payload = dict(
            base_pos=np.array([.4, .2, .9]),
            base_quat_xyzw=Rotation.from_euler('z', .7).as_quat(),
            names=['simulator_floor'], positions=np.array([[1., .3, -.06]]),
            rot_mats=np.array([np.eye(3)]), dims_array=np.array([[3., 2., .12]]),
        )

    def test_initial_world_has_no_invented_floor(self):
        self.assertEqual(self.planner._build_world_cfg().cuboid, [])

    def test_floor_is_only_supplied_shape_and_preserves_world_pose(self):
        self.assertEqual(self.planner.update_world_from_geoms(self.payload), 1)
        boxes = self.worlds[-1].cuboid
        self.assertEqual([b.name for b in boxes], ['simulator_floor'])
        box = boxes[0]
        base = Rotation.from_quat(self.payload['base_quat_xyzw'])
        np.testing.assert_allclose(base.apply(box.pose[:3])+self.payload['base_pos'], [1., .3, -.06], atol=1e-12)
        rotation = base * Rotation.from_quat(np.asarray(box.pose[3:])[[1,2,3,0]])
        np.testing.assert_allclose(rotation.as_matrix(), np.eye(3), atol=1e-12)
        np.testing.assert_allclose(box.dims, [3., 2., .12])

    def test_empty_refresh_clears_previous_collision_world(self):
        self.planner.update_world_from_geoms(self.payload)
        empty = dict(self.payload, names=[], positions=np.empty((0,3)), rot_mats=np.empty((0,3,3)), dims_array=np.empty((0,3)))
        self.assertEqual(self.planner.update_world_from_geoms(empty), 0)
        self.assertEqual(self.calls, ['clear', 'update', 'clear', 'update'])
        self.assertEqual(self.worlds[-1].cuboid, [])


if __name__ == '__main__':
    unittest.main()

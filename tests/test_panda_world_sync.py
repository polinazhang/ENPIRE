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

    def test_cylinder_cannot_silently_fall_back_to_a_box(self):
        malformed = dict(self.payload, geom_types=np.array([5]))
        with self.assertRaisesRegex(ValueError, "Missing collision surface"):
            self.planner.update_world_from_geoms(malformed)

    def test_mesh_surface_is_preserved_without_box_substitution(self):
        vertices=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1.]])
        faces=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
        payload=dict(self.payload, geom_types=np.array([7]), mesh_data={'simulator_floor':dict(vertices=vertices,faces=faces)})
        self.assertEqual(self.planner.update_world_from_geoms(payload), 1)
        world=self.worlds[-1]
        self.assertEqual(world.cuboid, [])
        self.assertEqual(len(world.mesh), 1)
        np.testing.assert_array_equal(world.mesh[0].vertices, vertices)
        np.testing.assert_array_equal(world.mesh[0].faces, faces)

    def test_measured_wrist_rotation_is_applied_to_pose_requests(self):
        self.planner._hand_to_eef_position=np.array([0.,0.,.1])
        self.planner._hand_to_eef_rotation=Rotation.from_euler('z',-90,degrees=True)
        position,quat=self.planner._eef_to_hand_pose(np.array([0.,0.,1.]),np.array([0.,0.,0.,1.]))
        np.testing.assert_allclose(position,[0,0,.9],atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(quat).as_matrix(),Rotation.from_euler('z',90,degrees=True).as_matrix(),atol=1e-12)

    def test_direct_sim_path_retains_thin_small_and_curved_geometry(self):
        import mujoco
        xml = """<mujoco><asset><mesh name="tiny" vertex="0 0 0 .01 0 0 0 .01 0 0 0 .01"/></asset>
        <worldbody><geom name="floor" type="box" pos="3 0 -.06" size="3 2 .06"/>
        <geom name="door" type="box" pos="0 .8 .3" size=".3 .01 .3"/>
        <geom name="round_bin" type="cylinder" pos=".6 .8 .2" size=".1 .2"/>
        <geom name="small_fork_part" type="mesh" mesh="tiny" pos="0 .8 .7"/>
        </worldbody></mujoco>"""
        model=mujoco.MjModel.from_xml_string(xml);data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        sim=SimpleNamespace(model=SimpleNamespace(_model=model),data=SimpleNamespace(_data=data))
        self.assertEqual(self.planner.update_world_from_sim(sim,np.zeros(3),[0,0,0,1]),4)
        world=self.worlds[-1]
        self.assertEqual({o.name for o in world.cuboid},{'floor','door'})
        self.assertEqual({o.name for o in world.mesh},{'round_bin','small_fork_part'})



if __name__ == '__main__':
    unittest.main()

"""Torso command contracts, persistent control, and planner synchronization."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from enpire.env.forge.cap.env.robocasa.env import RoboCasaEnv
from enpire.env.forge.cap.env.robocasa.skills import make_namespace
from enpire.env.forge.experimental import portal_motion_planner


def native_env(stuck=False):
    env = RoboCasaEnv.__new__(RoboCasaEnv)
    controller = SimpleNamespace(
        control_dim=1, joint_names=["torso"], qpos_index=[0], qvel_index=[0],
        input_type="delta", input_min=np.array([-1.]), input_max=np.array([1.]),
        output_min=np.array([-.05]), output_max=np.array([.05]),
    )
    data = SimpleNamespace(qpos=np.array([.2]), qvel=np.array([0.]))
    model = SimpleNamespace(jnt_range=np.array([[0., .34]]), joint_name2id=lambda _: 0)
    env.actions = []

    def step(action):
        env.actions.append(action.copy())
        if not stuck:
            data.qpos[0] += .025 * action[6]
        return {}, 0., False, {}

    env._env = SimpleNamespace(
        sim=SimpleNamespace(model=model, data=data), step=step, control_freq=20,
    )
    env._robot = SimpleNamespace(composite_controller=SimpleNamespace(
        part_controllers={"torso": controller},
    ))
    env._lock = threading.Lock()
    env._action_dim = 11
    env._action_splits = {"torso": (6, 7)}
    env._torso_height_target = None
    env._obs_generation = 0
    env._step_callback = None
    env._has_renderer = False
    env._recorder = None
    return env


def test_native_height_target_persists_without_changing_other_channels():
    env = native_env()
    raw = np.zeros(11)
    raw[6] = .2
    env._step_env_action(raw)
    np.testing.assert_array_equal(env.actions[-1], raw)
    result = env.command_torso_height(.12)
    assert result["success"] and abs(result["height_m"] - .12) < .002
    assert env.get_torso_state()["target_height_m"] == .12

    env._env.sim.data.qpos[0] -= .001
    next_action = np.linspace(-.3, .3, 11)
    original = next_action.copy()
    env._step_env_action(next_action)
    assert env.actions[-1][6] > 0  # correct the height drift
    np.testing.assert_array_equal(next_action, original)
    keep = np.arange(11) != 6
    np.testing.assert_array_equal(env.actions[-1][keep], original[keep])
    assert abs(env.get_torso_state()["height_m"] - .12) < .002


@pytest.mark.parametrize("height", [-.01, .35, float("nan"), float("inf")])
def test_invalid_height_never_changes_target_or_steps_physics(height):
    env = native_env()
    with pytest.raises(ValueError):
        env.command_torso_height(height)
    assert env.actions == []
    assert env._torso_height_target is None


def test_timeout_holds_achieved_height_instead_of_continuing_failed_move():
    env = native_env(stuck=True)
    result = env.command_torso_height(.12, timeout_s=.05)
    assert result["status"] == "Timeout"
    assert not result["success"]
    assert env._torso_height_target == .2


def test_interrupted_command_does_not_leave_an_unfinished_target_active():
    env = native_env()
    env._env.step = Mock(side_effect=KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        env.command_torso_height(.12)
    assert env._torso_height_target == .2


@pytest.mark.parametrize("role", ["agent", "script"])
def test_public_torso_tools_update_planner_at_the_achieved_height(monkeypatch, role):
    env = native_env()
    env.get_base_pose = lambda: {"base_pos": np.array([0., 0., .7 + env.get_torso_state()["height_m"]])}
    env.get_collision_geoms = lambda: {"base_pos": env.get_base_pose()["base_pos"]}
    planner = Mock()
    planner.update_world_from_geoms.return_value = 3
    monkeypatch.setattr(portal_motion_planner, "PortalMotionPlanner", lambda **kw: planner)
    namespace = make_namespace(env, runtime_role=role)
    assert callable(namespace["get_torso_state"])
    result = namespace["move_torso"](.12)
    assert result["success"]
    assert result["planner_obstacles"] == 3
    assert planner.update_world_from_geoms.call_count == 2
    payloads = [c.args[0] for c in planner.update_world_from_geoms.call_args_list]
    assert payloads[0]["base_pos"][2] == pytest.approx(.9)
    assert payloads[1]["base_pos"][2] == pytest.approx(.82)
    assert result["planner_base_position_m"][2] == pytest.approx(.82)
    if role == "script":
        assert "get_task_info" not in namespace


@pytest.mark.parametrize("fail_after_motion", [False, True])
def test_planner_failures_are_not_reported_as_success(monkeypatch, fail_after_motion):
    env = native_env()
    env.get_base_pose = lambda: {"base_pos": np.array([0., 0., .7 + env.get_torso_state()["height_m"]])}
    env.get_collision_geoms = lambda: {"base_pos": env.get_base_pose()["base_pos"]}
    planner = Mock()
    error = RuntimeError("planner unavailable")
    planner.update_world_from_geoms.side_effect = [3, error] if fail_after_motion else error
    monkeypatch.setattr(portal_motion_planner, "PortalMotionPlanner", lambda **kw: planner)
    result = make_namespace(env)["move_torso"](.12)
    assert not result["success"]
    assert result["status"] == "Planner_Update_Failed"
    assert "planner unavailable" in result["reason"]
    if not fail_after_motion:
        assert not env.actions

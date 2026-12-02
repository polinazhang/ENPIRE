# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-seed reflection must inspect the executed subprocess episode."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from enpire.env.forge.cap.agent import agent_step, robot_adapters
from enpire.env.forge.cap.agent.agent_context import AgentContext
from enpire.env.forge.cap.agent.agent_session import AgentRunSession
from enpire.env.forge.cap.agent.reflection import CompositeReflectionStrategy


@pytest.mark.parametrize("n_seeds, saved_images", [(1, True), (2, True), (1, False)])
def test_reflection_uses_episode_images(tmp_path, monkeypatch, n_seeds, saved_images):
    session = AgentRunSession(
        run_dir=tmp_path / "run", task="pick up fork", env_name=None
    )

    def fake_subprocess(cmd, **kwargs):
        output = Path(next(
            arg.split("=", 1)[1]
            for arg in cmd if arg.startswith("script_output_dir=")
        ))
        exec_id = int(output.name.split("_")[-1])
        (output / "result.json").write_text(
            json.dumps({"success": False, "score": 0.0})
        )
        (output / "exec.log").write_text("--- stdout ---\napproach failed\n")
        if saved_images:
            (output / "vis").mkdir()
            Image.fromarray(np.full((4, 8, 3), exec_id + 10, dtype=np.uint8)).save(
                output / "vis" / "top_before_after.png"
            )
        return SimpleNamespace(returncode=0, communicate=lambda **kw: ("", ""))

    monkeypatch.setattr(subprocess, "Popen", fake_subprocess)
    monkeypatch.setattr(robot_adapters, "get_robot_adapter", lambda config: None)
    monkeypatch.setattr(agent_step, "_ROOT_PATH", tmp_path)
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    visual = Mock(side_effect=lambda **kw: (
        f"observed episode {int(kw['image'][0][0, 0, 0]) - 10}"
    ))
    parent_camera = Mock(side_effect=AssertionError("parent is not the episode"))
    ctx = AgentContext(
        task="pick up fork",
        code="print('attempt')",
        session=session,
        namespace={"vlm_query": visual, "get_camera_image": parent_camera},
        frames_before={"top": np.zeros((4, 4, 3), dtype=np.uint8)},
        frames_after={"top": np.ones((4, 4, 3), dtype=np.uint8)},
        config=SimpleNamespace(
            task="pick up fork",
            execution=SimpleNamespace(
                n_seeds=n_seeds, seed_start=0, timeout_s=10,
                record=False, mode="sequential",
            ),
            reflect=True,
            max_iterations=2,
            reflection=SimpleNamespace(
                vlm_backend="gemini", vlm_model=None,
                scene_query="", analysis_prompt="",
            ),
        ),
    )

    agent_step.SubprocessExecutorStep().run(ctx)
    # Preserve the existing multi-seed Phase A; one seed uses direct reflection.
    assert visual.call_count == (n_seeds if n_seeds > 1 else 0)

    llm = Mock()
    llm.generate_text.return_value = "revise approach using visual evidence"
    strategy = CompositeReflectionStrategy([])
    strategy._llm = llm
    assert strategy.reflect(ctx) == "revise approach using visual evidence"
    parent_camera.assert_not_called()
    prompt = llm.generate_text.call_args.args[0]
    expected_calls = n_seeds if saved_images else 0
    assert visual.call_count == expected_calls
    assert ("parallel evaluation" in prompt) == (n_seeds > 1)
    for i in range(expected_calls):
        assert f"observed episode {i}" in prompt
    images = [call.kwargs["image"][0] for call in visual.call_args_list]
    assert sorted(int(image[0, 0, 0]) for image in images) == list(
        range(10, 10 + expected_calls)
    )
    for image in images:
        assert image.shape == (4, 8, 3)
        assert np.all(image == image[0, 0, 0])
    if n_seeds == 1 and saved_images:
        assert "before (left), after (right)" in visual.call_args.kwargs["image_labels"][0]
        assert "observed episode 0" in session.vision_scene_path(0).read_text()
    if not saved_images:
        assert "observed episode" not in prompt

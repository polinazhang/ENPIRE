"""Codex image transport and model selections used by the kitchen pipeline."""

import base64
import io
from pathlib import Path
import subprocess
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
from hydra import compose, initialize_config_dir

from enpire.env.forge.cap.agent.agent_config import register_configs
from enpire.env.forge.cap.agent.tools.vlm import query
from enpire.env.forge.cap.agent.tools.vlm.backends import codex


def test_codex_attaches_images_and_reads_final_response(monkeypatch):
    images = [np.full((8, 12, 3), value, dtype=np.uint8) for value in [25, 200]]

    def execute(command, **kwargs):
        assert command[:4] == ["codex", "--sandbox", "danger-full-access", "exec"]
        assert command[command.index("--model") + 1] == "gpt-6.1-sol"
        assert command[-2:] == ["--", "-"]
        assert "What changed?" in kwargs["input"]
        assert kwargs["check"] is True
        paths = [command[i + 1] for i, arg in enumerate(command) if arg == "--image"]
        for path, expected in zip(paths, images, strict=True):
            np.testing.assert_array_equal(np.array(Image.open(path)), expected)
        Path(command[command.index("--output-last-message") + 1]).write_text(
            "The gripper approached the handle."
        )

    monkeypatch.setattr(codex.subprocess, "run", execute)
    assert query("codex", text="What changed?", images=images) == (
        "The gripper approached the handle."
    )


def test_codex_failure_does_not_fall_back_to_another_model(monkeypatch):
    monkeypatch.setattr(
        codex.subprocess, "run",
        Mock(side_effect=subprocess.CalledProcessError(1, ["codex"])),
    )
    with pytest.raises(subprocess.CalledProcessError):
        query("codex", text="Describe this.", images=[])


@pytest.mark.parametrize("task", [
    "KitchenDishwasherFork", "KitchenTableFork", "KitchenOpenFridge",
])
def test_kitchen_resolves_codex_for_every_model_role(task):
    register_configs()
    config_dir = Path(__file__).resolve().parents[1] / "enpire/env/forge/experiments"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="config", overrides=[
            "experiment=slide_dishwasher_rack", f"env.name=robocasa:{task}",
        ])
    assert cfg.llm.backend == "bridge:openai_codex"
    assert cfg.llm.model == "gpt-6.1-sol"
    for role in [cfg.reflection, cfg.reward, cfg.skill_reflection]:
        assert role.vlm_backend == "codex"
        assert role.vlm_model == "gpt-6.1-sol"
    assert cfg.reflect_model is None  # inherits cfg.llm.model
    assert cfg.review_model is None


def test_model_configuration_remains_user_overridable():
    register_configs()
    config_dir = Path(__file__).resolve().parents[1] / "enpire/env/forge/experiments"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="config", overrides=[
            "reflection=gemini", "llm=bridge_claude",
        ])
    assert cfg.reflection.vlm_backend == "gemini"
    assert cfg.llm.backend == "bridge:claude_code"


def test_mcp_visual_query_uses_shared_codex_transport(monkeypatch):
    from enpire.env.forge.cap.bridge import cap_mcp_server
    from enpire.env.forge.cap.agent.tools import vlm

    image = np.full((8, 12, 3), 80, dtype=np.uint8)
    encoded = io.BytesIO()
    Image.fromarray(image).save(encoded, format="PNG")
    monkeypatch.setattr(cap_mcp_server, "_api_get", lambda path: {
        "ok": True, "image": base64.b64encode(encoded.getvalue()).decode(),
    })
    transport = Mock(return_value="A handle is visible.")
    monkeypatch.setattr(vlm, "query", transport)
    assert cap_mcp_server.vlm_query("What is visible?") == "A handle is visible."
    assert transport.call_args.args == ("codex",)
    np.testing.assert_array_equal(transport.call_args.kwargs["images"][0], image)

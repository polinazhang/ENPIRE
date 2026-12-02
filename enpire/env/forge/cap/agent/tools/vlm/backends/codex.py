# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image queries through the locally authenticated Codex CLI."""

from pathlib import Path
import subprocess
import tempfile
from typing import Any

import numpy as np

from enpire.env.forge.cap.agent.tools.vlm.transport import register


class CodexBackend:
    name = "codex"

    def generate(
        self,
        *,
        text: str,
        images: list[np.ndarray],
        model: str | None = None,
        temperature: float = 0.2,
        reasoning_effort: str = "low",
        **_kw: Any,
    ) -> str:
        from PIL import Image

        with tempfile.TemporaryDirectory(prefix="enpire-codex-vision-") as folder:
            root = Path(folder)
            output = root / "response.txt"
            command = [
                "codex", "--sandbox", "danger-full-access", "exec",
                "--model", model or "gpt-6.1-sol",
                "-c", f'model_reasoning_effort="{reasoning_effort}"',
                "--ephemeral", "--skip-git-repo-check",
                "--cd", str(root), "--output-last-message", str(output),
            ]
            for i, image in enumerate(images):
                path = root / f"image_{i}.png"
                Image.fromarray(np.asarray(image)).save(path)
                command.extend(["--image", str(path)])
            command.extend(["--", "-"])
            subprocess.run(
                command,
                input=(
                    "Analyze the attached images and answer the question directly. "
                    "Do not run tools, modify files, or control the robot.\n\n" + text
                ),
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=True,
                timeout=300,
            )
            response = output.read_text(encoding="utf-8").strip()
            if not response:
                raise RuntimeError("Codex returned an empty visual response")
            return response


register("codex", CodexBackend)

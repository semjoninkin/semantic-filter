# SPDX-License-Identifier: CC0-1.0
"""File-type detection.

Input: a file name or path.
Output: the file type, or None for a file whose content is not scanned.
Depends only on the standard library.
"""

from __future__ import annotations

from pathlib import Path

CONFIG_TYPES = ("yaml", "shell", "dockerfile")


def detect_file_type(path: Path | str) -> str | None:
    """Return the content type of a file based on its name."""
    name = Path(path).name
    if name.endswith(".md"):
        return "markdown"
    if name.endswith(".py"):
        return "python"
    if name.endswith(".txt"):
        return None
    if name.endswith((".yaml", ".yml")):
        return "yaml"
    if name.endswith((".sh", ".bash")):
        return "shell"
    if (
        name == "Dockerfile"
        or name.startswith("Dockerfile.")
        or name.endswith(".Dockerfile")
    ):
        return "dockerfile"
    return None

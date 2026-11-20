"""Hierarchical texture groups from the mod, the folders and the words of the file name.

Textures that belong together (``oak_planks``, ``oak_log`` and ``oak_log_top``; the skin tones of one minecolonies
citizen job; every hanging sign) should be drawn alike. A texture's group is its mod and folders plus the shortest
prefix of name words it shares with a sibling in the same folder; with no shared prefix, the folder itself is the
group. The group is the render seed, and the mod and folder words give the prompt its context.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

# Words of a file name: lower-case runs and digit runs, after splitting camelCase.
_WORD = re.compile(r"[a-z]+|\d+")
_CAMEL = re.compile(r"([a-z])([A-Z])")
VANILLA_NAMESPACE = "minecraft"
# Face portraits of mob or citizen icons (minecolonies ``entity_icon``).
FACE_ICON_FOLDER = "entity_icon"


def is_face_icon(relative_path: Path) -> bool:
    """True for face portrait icons (an ``entity_icon`` folder)."""
    return FACE_ICON_FOLDER in relative_path.parts


def name_tokens(stem: str) -> list[str]:
    """Words of a file name split on snake_case, kebab-case, camelCase and digits (``blueIce-slab2`` -> 4 words)."""
    return _WORD.findall(_CAMEL.sub(r"\1_\2", stem).lower())


def _namespace_and_folders(relative_path: Path) -> tuple[str, list[str]]:
    parts = relative_path.parts
    namespace = parts[1] if len(parts) > 2 and parts[0] == "assets" else ""
    folders = list(parts[parts.index("textures") + 1 : -1]) if "textures" in parts else list(parts[:-1])
    return namespace, folders


def folder_context(relative_path: Path) -> str:
    """The mod and folders in words, e.g. ``minecolonies mod, entity / citizen / modern``."""
    namespace, folders = _namespace_and_folders(relative_path)
    owner = namespace if namespace == VANILLA_NAMESPACE else f"{namespace} mod"
    words = " / ".join(folder.replace("_", " ") for folder in folders)
    return ", ".join(part for part in (owner if namespace else "", words) if part)


def _shared_prefix(first: list[str], second: list[str]) -> list[str]:
    shared: list[str] = []
    for left, right in zip(first, second):
        if left != right:
            break
        shared.append(left)
    return shared


def texture_group(relative_path: Path, sibling_stems: Iterable[str]) -> str:
    """Group key: ``mod/folders`` plus the shortest word prefix shared with a sibling (``mod/block/oak``).

    Parameters
    ----------
    relative_path : Path
        Texture path inside the pack (``assets/<mod>/textures/...``).
    sibling_stems : Iterable[str]
        File stems in the same folder; the texture's own stem may be among them.

    Returns
    -------
    str
        The group key; textures of one folder with no shared name prefix share the folder key.
    """
    namespace, folders = _namespace_and_folders(relative_path)
    tokens = name_tokens(relative_path.stem)
    prefixes = [
        _shared_prefix(tokens, name_tokens(stem)) for stem in sibling_stems if stem != relative_path.stem
    ]
    # A prefix counts only when it holds a word: "1_glow" and "1_dark" are not one material.
    meaningful = [prefix for prefix in prefixes if any(word.isalpha() for word in prefix)]
    shortest = min(meaningful, key=len) if meaningful else []
    return "/".join(part for part in (namespace, *folders, "_".join(shortest)) if part)

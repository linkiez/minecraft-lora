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


# Armour pieces as items (``scarlet_robe_chest``, ``iron_helmet``) and the model textures they are worn as.
ARMOR_SLOTS = frozenset({"head", "chest", "legs", "feet", "helmet", "chestplate", "leggings", "boots"})
# Words after the set name in a model texture file (``iron_layer_1``, ``robe_glowmask``, ``leather_layer_2_overlay``).
_ARMOR_MODEL_SUFFIX = frozenset({"layer", "overlay", "glowmask", "semi", "glow", "emissive"})
# Vanilla names the same material differently in the item and in the model.
_ARMOR_MATERIAL_ALIASES = {"golden": "gold"}
_ARMOR_MODEL_FOLDERS = frozenset({"armor", "armor_alt"})
_EQUIPMENT_FOLDER = "equipment"


def _strip_model_suffix(tokens: list[str]) -> list[str]:
    while len(tokens) > 1 and (tokens[-1] in _ARMOR_MODEL_SUFFIX or tokens[-1].isdigit()):
        tokens = tokens[:-1]
    return tokens


def armor_set(relative_path: Path) -> str | None:
    """The armour set a texture belongs to (``mod/scarlet_robe``), shared by its items and its UV models.

    A set's inventory icons (``item/scarlet_robe_head``) and the texture drawn on the worn model
    (``armor/scarlet_robe``, ``models/armor/iron_layer_1``, ``entity/equipment/humanoid/iron``) are the same object, so
    they take the same group (hence the same seed). Armour trims are never drawn and have no set.

    Returns
    -------
    str | None
        ``namespace/set name``, or None when the texture is not part of an armour set.
    """
    namespace, folders = _namespace_and_folders(relative_path)
    if "trim" in folders or "trims" in folders:
        return None
    tokens = name_tokens(relative_path.stem)
    if folders == ["item"]:
        if len(tokens) < 2 or tokens[-1] not in ARMOR_SLOTS:
            return None
        tokens = tokens[:-1]
    elif _ARMOR_MODEL_FOLDERS & set(folders) or (_EQUIPMENT_FOLDER in folders and any(f.startswith("humanoid") for f in folders)):
        tokens = _strip_model_suffix(tokens)
    else:
        return None
    tokens = [_ARMOR_MATERIAL_ALIASES.get(token, token) for token in tokens]
    return f"{namespace}/{'_'.join(tokens)}"

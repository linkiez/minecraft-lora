import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from harmonise_variants import (
    blend_onto_anchor,
    cluster_variants,
    harmonise_pack,
    source_difference,
    variant_group_key,
)
from qwen_texture_processing import texture_family_name

BLOCK_DIR = Path("assets/mod/textures/block")


def variant_source(dot: tuple[int, int, int] | None) -> Image.Image:
    """A 16 px stone tile, optionally with a 2 px indicator in the middle."""
    image = Image.new("RGBA", (16, 16), (90, 90, 100, 255))
    if dot is not None:
        image.paste(Image.new("RGBA", (2, 2), (*dot, 255)), (7, 7))
    return image


def test_numbered_and_state_variants_share_a_family() -> None:
    assert texture_family_name(Path("respawn_anchor_side4.png")) == "respawn_anchor"
    assert texture_family_name(Path("heat_level_3.png")) == "heat"
    assert texture_family_name(Path("crops/tomato/stage5.png")) == "stage"
    assert variant_group_key(BLOCK_DIR / "lamp_on.png") == variant_group_key(BLOCK_DIR / "lamp_off.png")
    assert variant_group_key(BLOCK_DIR / "lamp_on.png") != variant_group_key(BLOCK_DIR / "other/lamp_on.png")


def test_source_difference_marks_only_changed_pixels_and_rejects_unrelated_sources() -> None:
    difference = source_difference(variant_source(None), variant_source((250, 220, 40)))

    assert difference is not None and int(difference.sum()) == 4 and difference[7, 7]
    assert source_difference(variant_source(None), Image.new("RGBA", (16, 16), (200, 30, 30, 255))) is None
    assert source_difference(variant_source(None), Image.new("RGBA", (32, 32), (90, 90, 100, 255))) is None


def test_clusters_collect_close_variants_under_the_first_member() -> None:
    sources = {
        BLOCK_DIR / "anchor_side0.png": variant_source(None),
        BLOCK_DIR / "anchor_side1.png": variant_source((250, 220, 40)),
        BLOCK_DIR / "anchor_top.png": Image.new("RGBA", (16, 16), (200, 30, 30, 255)),
    }

    clusters = cluster_variants(sources)

    assert [(anchor.name, sorted(m.name for m in members)) for anchor, members in clusters] == [
        ("anchor_side0.png", ["anchor_side1.png"])
    ]


def test_blend_keeps_the_anchor_drawing_and_takes_only_the_changed_region_from_the_member() -> None:
    anchor = Image.new("RGBA", (160, 160), (10, 20, 30, 255))
    member = Image.new("RGBA", (160, 160), (200, 210, 220, 255))
    difference = np.zeros((16, 16), dtype=bool)
    difference[7:9, 7:9] = True

    blended = np.asarray(blend_onto_anchor(anchor, member, difference))

    assert tuple(blended[5, 5]) == (10, 20, 30, 255)
    assert tuple(blended[80, 80]) == (200, 210, 220, 255)


def test_harmonise_pack_rewrites_members_once_and_regenerates_their_maps(tmp_path: Path) -> None:
    source_dir, pack = tmp_path / "src", tmp_path / "pack"
    sources: dict[Path, Path] = {}
    for name, dot, colour in (("anchor_side0", None, (10, 20, 30)), ("anchor_side1", (250, 220, 40), (200, 210, 220))):
        relative = BLOCK_DIR / f"{name}.png"
        source_path = source_dir / f"{name}.png"
        source_path.parent.mkdir(parents=True, exist_ok=True)
        variant_source(dot).save(source_path)
        (pack / relative).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), colour).save(pack / relative)
        sources[relative] = source_path

    assert harmonise_pack(pack, sources, tmp_path / "refs") == 1

    member = Image.open(pack / BLOCK_DIR / "anchor_side1.png")
    assert member.mode == "RGB"
    assert member.getpixel((4, 4)) == (10, 20, 30) and member.getpixel((32, 32)) == (200, 210, 220)
    assert (pack / BLOCK_DIR / "anchor_side1_n.png").is_file() and (pack / BLOCK_DIR / "anchor_side1_s.png").is_file()
    assert Image.open(pack / BLOCK_DIR / "anchor_side0.png").getpixel((32, 32)) == (10, 20, 30)
    assert harmonise_pack(pack, sources, tmp_path / "refs") == 0  # idempotent

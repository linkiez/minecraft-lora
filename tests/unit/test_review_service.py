import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from review_service import ReviewService, UnknownTexture

GEM = Path("assets/mod/textures/item/gem.png")
SWORD = Path("assets/mod/textures/item/sword.png")
STONE = Path("assets/mod/textures/block/stone.png")
BUTTON = Path("assets/mod/textures/gui/button.png")
TRIM = Path("assets/mod/textures/trims/models/armor/spire.png")
BROWN = (90, 60, 30, 255)


def make_service(tmp_path: Path, rendered: list[str | None] | None = None) -> ReviewService:
    sources = {}
    for relative in (GEM, SWORD, STONE, BUTTON, TRIM):
        source = tmp_path / "src" / relative.name
        source.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGBA", (16, 16), BROWN).save(source)
        sources[relative] = source

    def render(frame: Image.Image, _: str, __: str, seed: str | None, **___: str) -> Image.Image:
        if rendered is not None:
            rendered.append(seed)
        return Image.new("RGBA", (64, 64), (30, 90, 60, 255))

    return ReviewService(
        sources, tmp_path / "pack", tmp_path / "candidates", render, resolution=64, normal_strength=2.0
    )


def generate(service: ReviewService, relative: Path) -> None:
    target = service.output_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (64, 64), (200, 0, 0, 255)).save(target)


def test_lists_only_generatable_textures_with_category_and_status(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    generate(service, GEM)

    listing = service.list_textures()

    paths = {item["path"]: item for item in listing["items"]}
    assert TRIM.as_posix() not in paths  # armour trims are never generated
    assert listing["total"] == 4
    assert paths[GEM.as_posix()]["category"] == "item" and paths[GEM.as_posix()]["status"] == "generated"
    assert paths[STONE.as_posix()]["status"] == "pending"
    assert paths[BUTTON.as_posix()]["category"] == "gui" and paths[BUTTON.as_posix()]["regenerable"] is False
    assert paths[GEM.as_posix()]["regenerable"] is True


def test_filters_and_paginates(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    generate(service, GEM)

    assert [i["path"] for i in service.list_textures(category="block")["items"]] == [STONE.as_posix()]
    assert [i["path"] for i in service.list_textures(status="generated")["items"]] == [GEM.as_posix()]
    assert [i["path"] for i in service.list_textures(search="SWOR")["items"]] == [SWORD.as_posix()]
    page = service.list_textures(page=2, size=3)
    assert page["total"] == 4 and len(page["items"]) == 1


def test_serves_source_generated_and_resized_images(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    generate(service, GEM)

    source = Image.open(io.BytesIO(service.image("source", GEM)))
    generated = Image.open(io.BytesIO(service.image("generated", GEM, max_side=32)))

    assert source.size == (16, 16)
    assert generated.size == (32, 32)
    with pytest.raises(FileNotFoundError):
        service.image("generated", STONE)


def test_rejects_paths_outside_the_texture_catalog(tmp_path: Path) -> None:
    service = make_service(tmp_path)

    with pytest.raises(UnknownTexture):
        service.image("source", Path("../../etc/passwd"))
    with pytest.raises(UnknownTexture):
        service.regenerate(Path("assets/mod/textures/item/missing.png"))


def test_regenerating_writes_a_candidate_and_leaves_the_pack_untouched(tmp_path: Path) -> None:
    seeds: list[str | None] = []
    service = make_service(tmp_path, seeds)
    generate(service, GEM)
    before = (service.output_root / GEM).read_bytes()

    seed = service.regenerate(GEM, seed=42)

    assert seed == 42 and seeds == ["mod/item#seed42"]
    assert (service.output_root / GEM).read_bytes() == before
    assert service.candidates(GEM) == [42]
    candidate = Image.open(io.BytesIO(service.image("candidate", GEM, seed=42))).convert("RGBA")
    assert candidate.getpixel((10, 10)) == (30, 90, 60, 255)
    assert service.list_textures(search="gem")["items"][0]["candidates"] == [42]


def test_regenerating_without_a_seed_picks_a_new_one_each_time(tmp_path: Path) -> None:
    service = make_service(tmp_path)

    first, second = service.regenerate(GEM), service.regenerate(GEM)

    assert first != second and sorted(service.candidates(GEM)) == sorted([first, second])


def test_gui_textures_cannot_be_regenerated(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        make_service(tmp_path).regenerate(BUTTON)


def test_accepting_a_candidate_replaces_the_texture_and_its_maps(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    generate(service, STONE)
    seed = service.regenerate(STONE, seed=5)
    candidate = (service.candidates_root / str(seed) / STONE).read_bytes()

    service.accept(STONE, seed)

    assert (service.output_root / STONE).read_bytes() == candidate
    assert (service.output_root / STONE.with_name("stone_n.png")).is_file()
    assert (service.output_root / STONE.with_name("stone_s.png")).is_file()
    assert service.candidates(STONE) == []  # the candidates of an accepted texture are cleaned up


def test_discarding_removes_only_that_candidate(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    first, second = service.regenerate(GEM, seed=1), service.regenerate(GEM, seed=2)

    service.discard(GEM, first)

    assert service.candidates(GEM) == [second]

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from item_sequences import match_anchor, run_after_anchors, sequence_anchors

ITEM = "assets/mod/textures/item"


def bow(tmp_path: Path, name: str, string_x: int, colour=(120, 80, 30, 255)) -> Path:
    image = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    for y in range(2, 14):
        image.putpixel((4, y), colour)
        image.putpixel((5, y), colour)
    for y in range(3, 13):
        image.putpixel((string_x, y), (220, 220, 220, 255))
    path = tmp_path / f"{name}.png"
    image.save(path)
    return path


def test_later_frames_of_an_item_sequence_point_to_the_first_one(tmp_path: Path) -> None:
    sources = {Path(f"{ITEM}/bow_pulling_{index}.png"): bow(tmp_path, f"p{index}", 8 + index) for index in range(3)}

    anchors = sequence_anchors(sources)

    first = Path(f"{ITEM}/bow_pulling_0.png")
    assert anchors == {Path(f"{ITEM}/bow_pulling_1.png"): first, Path(f"{ITEM}/bow_pulling_2.png"): first}


def test_numbered_items_that_look_different_are_not_a_sequence(tmp_path: Path) -> None:
    sources = {
        Path(f"{ITEM}/disc_1.png"): bow(tmp_path, "d1", 8),
        Path(f"{ITEM}/disc_2.png"): bow(tmp_path, "d2", 8, colour=(30, 60, 200, 255)),
    }

    assert sequence_anchors(sources) == {}


def test_only_item_textures_are_sequenced(tmp_path: Path) -> None:
    sources = {Path(f"assets/mod/textures/block/lamp_{index}.png"): bow(tmp_path, f"l{index}", 8) for index in range(2)}

    assert sequence_anchors(sources) == {}


def test_a_frame_starts_only_after_its_anchor_finished() -> None:
    first, second, other = Path("a_0.png"), Path("a_1.png"), Path("b.png")
    finished: set[Path] = set()
    started_after_anchor: dict[Path, bool] = {}
    lock = threading.Lock()

    def run(path: Path) -> bool:
        with lock:
            started_after_anchor[path] = first in finished
        with lock:
            finished.add(path)
        return True

    with ThreadPoolExecutor(max_workers=3) as executor:
        done = [path for path, future in run_after_anchors(executor, [second, other, first], {second: first}, run)]

    assert sorted(done) == sorted([first, second, other])
    assert started_after_anchor[second] is True


def test_animated_items_are_not_sequenced(tmp_path: Path) -> None:
    sources = {Path(f"{ITEM}/bow_pulling_{index}.png"): bow(tmp_path, f"a{index}", 8 + index) for index in range(2)}
    Path(f"{sources[Path(f'{ITEM}/bow_pulling_0.png')]}.mcmeta").write_text("{}")

    assert sequence_anchors(sources) == {}


def test_a_released_frame_runs_before_textures_still_waiting() -> None:
    anchor, member = Path("a_0.png"), Path("a_1.png")
    others = [Path(f"z{index}.png") for index in range(4)]
    order: list[Path] = []

    def run(path: Path) -> bool:
        order.append(path)
        return True

    with ThreadPoolExecutor(max_workers=1) as executor:
        list(run_after_anchors(executor, [anchor, member, *others], {member: anchor}, run, in_flight=1))

    assert order[:2] == [anchor, member]


def test_a_frame_keeps_the_anchor_drawing_where_its_source_did_not_change(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    first, second = Path(f"{ITEM}/bow_pulling_0.png"), Path(f"{ITEM}/bow_pulling_1.png")
    sources = {first: bow(tmp_path, "s0", 8), second: bow(tmp_path, "s1", 12)}
    for relative, colour in ((first, (10, 20, 30, 255)), (second, (200, 210, 220, 255))):
        (pack / relative).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGBA", (160, 160), colour).save(pack / relative)

    assert match_anchor(pack, sources, first, second, tmp_path / "refs") is True

    member = Image.open(pack / second).convert("RGBA")
    assert member.getpixel((45, 80)) == (10, 20, 30, 255)  # bow arm: unchanged in the source, anchor drawing
    assert member.getpixel((125, 80)) == (200, 210, 220, 255)  # moved string: the frame's own drawing
    assert not (pack / f"{ITEM}/bow_pulling_1_n.png").exists()  # items get no PBR maps
    assert match_anchor(pack, sources, first, second, tmp_path / "refs") is False  # already matched

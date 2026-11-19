"""Find item texture sequences (bow_pulling_0..2, compass_00..31) so their frames are drawn alike.

Each item texture is rendered on its own, so the frames of one sequence came out as different drawings. The first
frame of a sequence is the anchor: the later frames share its seed, are rendered after it, and are rebuilt as the
anchor's drawing plus their own drawing where their source differs from the anchor's (``harmonise_member``). Sending
the anchor's drawing to the model as a reference image was tried: the model then copied the anchor's pose as well.
A sequence is a family of names in one directory (``texture_family_name``) whose members reuse the anchor's colour
palette; numbered items that only share a name (``unique_dagger_1``/``_2``) use other colours and stay independent.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Executor, Future, wait
from pathlib import Path

import numpy as np
from PIL import Image

from harmonise_variants import harmonise_member, pixel_difference
from purebdcraft_creative import texture_category
from qwen_texture_processing import texture_family_name

# Two colours match when every RGB channel is within this distance.
PALETTE_TOLERANCE = 24
# A member belongs to the anchor's sequence when at least this share of its visible pixels use the anchor's colours.
# Measured on mod items: frames of one sequence cover 1.0, different numbered items 0.9 or less.
MIN_PALETTE_COVERAGE = 0.95
CHUNK = 4096
# Paths submitted to the executor at once: enough to keep every worker and the GPU queue busy.
IN_FLIGHT = 8


def _visible_colours(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGBA"), dtype=np.int16)
    return pixels[pixels[..., 3] > 0][:, :3]


def palette_coverage(anchor: Path, member: Path) -> float:
    """Share of the member's visible pixels whose colour also appears in the anchor (0 when either is empty)."""
    palette = np.unique(_visible_colours(anchor), axis=0)
    colours = _visible_colours(member)
    if len(palette) == 0 or len(colours) == 0:
        return 0.0
    matched = sum(
        int((np.abs(chunk[:, None, :] - palette[None, :, :]).max(axis=2).min(axis=1) <= PALETTE_TOLERANCE).sum())
        for chunk in (colours[start : start + CHUNK] for start in range(0, len(colours), CHUNK))
    )
    return matched / len(colours)


def sequence_anchors(sources: dict[Path, Path]) -> dict[Path, Path]:
    """Map each later frame of an item sequence to the sequence's first frame.

    Parameters
    ----------
    sources : dict[Path, Path]
        Relative texture path to its source file.

    Returns
    -------
    dict[Path, Path]
        Member relative path to anchor relative path; textures outside a sequence are absent.
    """
    families: dict[Path, list[Path]] = defaultdict(list)
    for relative_path, source in sources.items():
        family = texture_family_name(relative_path)
        # An animated item is a strip of frames; it cannot serve as, or be matched to, one drawn frame.
        animated = Path(f"{source}.mcmeta").is_file()
        if texture_category(relative_path) == "item" and family != relative_path.stem and not animated:
            families[relative_path.with_name(family)].append(relative_path)
    anchors: dict[Path, Path] = {}
    for members in families.values():
        anchor, *others = sorted(members)
        for member in others:
            if palette_coverage(sources[anchor], sources[member]) >= MIN_PALETTE_COVERAGE:
                anchors[member] = anchor
    return anchors


def match_anchor(
    pack_root: Path,
    sources: dict[Path, Path],
    anchor: Path,
    member: Path,
    reference_root: Path | None,
    normal_strength: float = 2.0,
) -> bool:
    """Rebuild a generated sequence frame onto its anchor's drawing; False when it was not (or could not be) changed."""
    if not (pack_root / anchor).is_file() or not (pack_root / member).is_file():
        return False
    with Image.open(sources[anchor]) as first, Image.open(sources[member]) as second:
        difference = pixel_difference(first, second)
    if difference is None:
        return False
    return harmonise_member(pack_root, anchor, member, difference, reference_root, normal_strength)


def run_after_anchors(
    executor: Executor,
    paths: Iterable[Path],
    anchors: dict[Path, Path],
    run: Callable[[Path], bool],
    in_flight: int = IN_FLIGHT,
) -> Iterator[tuple[Path, Future[bool]]]:
    """Run every path on the executor, starting a sequence member only once its anchor has finished.

    At most ``in_flight`` paths are submitted at a time, so a member released by its anchor goes ahead of the
    textures still waiting instead of behind the whole batch. Members whose anchor is not among ``paths`` (already
    generated) are ready at once. Yields each path with its finished future, in completion order.
    """
    paths = list(paths)
    queued = set(paths)
    waiting: dict[Path, list[Path]] = defaultdict(list)
    ready: deque[Path] = deque()
    for path in paths:
        anchor = anchors.get(path)
        if anchor is not None and anchor in queued and anchor != path:
            waiting[anchor].append(path)
        else:
            ready.append(path)
    futures: dict[Future[bool], Path] = {}
    while ready or futures:
        while ready and len(futures) < max(1, in_flight):
            path = ready.popleft()
            futures[executor.submit(run, path)] = path
        done, _ = wait(futures, return_when=FIRST_COMPLETED)
        for future in done:
            path = futures.pop(future)
            ready.extendleft(reversed(waiting.pop(path, [])))
            yield path, future

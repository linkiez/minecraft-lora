"""Backend of the texture review UI: list generated textures, serve images and redraw one with another seed.

A regenerated texture never touches the pack: it is written, with its PBR maps, into a candidate folder named after the
seed (``<candidates>/<seed>/<pack path>``). The reviewer compares the candidate with the current texture and the source,
then accepts it (copied into the pack) or discards it.
"""

from __future__ import annotations

import io
import os
import secrets
import shutil
import threading
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from prepare_qwen_edit_training_dataset import load_frames
from qwen_structural_processing import is_gui_texture
from qwen_texture_processing import process_texture, resolve_items, selection_category

RenderFrame = Callable[..., Image.Image]
MAX_SEED = 2**31 - 1
DEFAULT_PAGE_SIZE = 48
# Images at least this wide are resampled smoothly when shrunk; smaller ones (pixel art) keep hard edges.
PIXEL_ART_WIDTH = 64
IMAGE_KINDS = ("source", "generated", "candidate")


class UnknownTexture(LookupError):
    """The requested path is not a texture of the catalog (this also blocks any path outside it)."""


def category_of(relative_path: Path) -> str:
    """Review category: ``gui`` for interface graphics, otherwise the generation category."""
    if is_gui_texture(relative_path):
        return "gui"
    return selection_category(relative_path) or "texture"


class ReviewService:
    """Catalog, image access and seed regeneration for the textures of one pack.

    Parameters
    ----------
    sources : dict[Path, Path]
        Pack-relative texture path to its source file (``discover_textures``).
    output_root : Path
        The generated pack.
    candidates_root : Path
        Where regenerated candidates are kept, one folder per seed.
    render_frame : RenderFrame
        The model renderer used by the pipeline.
    """

    def __init__(
        self,
        sources: dict[Path, Path],
        output_root: Path,
        candidates_root: Path,
        render_frame: RenderFrame,
        resolution: int = 1024,
        normal_strength: float = 2.0,
    ) -> None:
        self.sources = sources
        self.catalog = sorted(path for path, _ in resolve_items(sources, [], False, None, None))
        self.output_root = output_root
        self.candidates_root = candidates_root
        self.render_frame = render_frame
        self.resolution = resolution
        self.normal_strength = normal_strength
        self._render_lock = threading.Lock()

    def _known(self, relative_path: Path) -> Path:
        path = Path(relative_path)
        if path not in self.sources:
            raise UnknownTexture(str(relative_path))
        return path

    def candidates(self, relative_path: Path) -> list[int]:
        """Seeds that have a candidate for this texture, oldest first."""
        if not self.candidates_root.is_dir():
            return []
        folders = [f for f in self.candidates_root.iterdir() if f.name.isdigit() and (f / relative_path).is_file()]
        return [int(f.name) for f in sorted(folders, key=lambda f: (f / relative_path).stat().st_mtime)]

    def list_textures(
        self,
        category: str | None = None,
        status: str | None = None,
        search: str | None = None,
        page: int = 1,
        size: int = DEFAULT_PAGE_SIZE,
    ) -> dict:
        """One page of the catalog, filtered by category, status (``generated``/``pending``) and a name search."""
        needle = (search or "").lower()
        matching = []
        for path in self.catalog:
            kind = category_of(path)
            done = (self.output_root / path).is_file()
            if category and kind != category:
                continue
            if status and (status == "generated") != done:
                continue
            if needle and needle not in path.as_posix().lower():
                continue
            matching.append((path, kind, done))
        start = (max(1, page) - 1) * size
        items = [
            {
                "path": path.as_posix(),
                "category": kind,
                "status": "generated" if done else "pending",
                "regenerable": kind != "gui",
                "candidates": self.candidates(path),
            }
            for path, kind, done in matching[start : start + size]
        ]
        return {"total": len(matching), "page": max(1, page), "size": size, "items": items}

    def _image_path(self, kind: str, relative_path: Path, seed: int | None) -> Path:
        path = self._known(relative_path)
        if kind == "source":
            return self.sources[path]
        if kind == "generated":
            return self.output_root / path
        if kind == "candidate" and seed is not None:
            return self.candidates_root / str(seed) / path
        raise ValueError(f"Unknown image kind {kind!r}; expected one of {IMAGE_KINDS}")

    def image(self, kind: str, relative_path: Path, seed: int | None = None, max_side: int | None = None) -> bytes:
        """PNG bytes of the first frame of the source, the generated texture or a candidate, optionally shrunk."""
        file = self._image_path(kind, relative_path, seed)
        if not file.is_file():
            raise FileNotFoundError(str(relative_path))
        frame = load_frames(file)[0].convert("RGBA")
        if max_side and max(frame.size) > max_side:
            scale = max_side / max(frame.size)
            resample = Image.Resampling.LANCZOS if frame.width >= PIXEL_ART_WIDTH else Image.Resampling.NEAREST
            frame = frame.resize((max(1, round(frame.width * scale)), max(1, round(frame.height * scale))), resample)
        buffer = io.BytesIO()
        frame.save(buffer, format="PNG")
        return buffer.getvalue()

    def regenerate(self, relative_path: Path, seed: int | None = None) -> int:
        """Draw the texture again with ``seed`` (a random new one by default) into a candidate; returns the seed."""
        path = self._known(relative_path)
        if category_of(path) == "gui":
            raise ValueError("GUI textures are only enlarged; there is nothing to redraw with another seed")
        if path not in self.catalog:
            raise ValueError("This texture is never generated")
        chosen = secrets.randbelow(MAX_SEED) if seed is None else seed
        root = self.candidates_root / str(chosen)
        with self._render_lock:  # one render at a time: the GPU serialises them anyway
            process_texture(
                self.sources[path], root / path, root, None, self.resolution, self.normal_strength,
                self.render_frame, overwrite=True, native_alpha=True, seed_salt=str(chosen),
            )
        return chosen

    @staticmethod
    def _files_of(root: Path, relative_path: Path) -> list[Path]:
        stem = relative_path.stem
        names = [relative_path.name, f"{stem}_n.png", f"{stem}_s.png"]
        found = [root / relative_path.with_name(name) for name in names]
        return [*found, *(Path(f"{file}.mcmeta") for file in found)]

    def accept(self, relative_path: Path, seed: int) -> None:
        """Copy a candidate (texture, maps and metadata) into the pack and drop every candidate of the texture."""
        path = self._known(relative_path)
        root = self.candidates_root / str(seed)
        if not (root / path).is_file():
            raise FileNotFoundError(f"No candidate with seed {seed}")
        for file in self._files_of(root, path):
            if file.is_file():
                target = self.output_root / file.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(f".{target.name}.tmp")
                shutil.copy2(file, temporary)
                os.replace(temporary, target)
        for other in self.candidates(path):
            self.discard(path, other)

    def discard(self, relative_path: Path, seed: int) -> None:
        """Delete one candidate."""
        path = self._known(relative_path)
        root = self.candidates_root / str(seed)
        for file in self._files_of(root, path):
            file.unlink(missing_ok=True)

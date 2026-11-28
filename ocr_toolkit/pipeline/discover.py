"""Discover images and validate their output names before a batch starts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTENSIONS = frozenset({".tif", ".tiff", ".jpg", ".jpeg", ".png"})


@dataclass(frozen=True)
class ImageSpec:
    """An absolute source path and its relative name, including image extension."""

    image_path: Path
    relative_path: Path


def _raise_walk_error(error: OSError) -> None:
    raise error


def discover(root: Path) -> list[ImageSpec]:
    """Find JPEG, PNG, and TIFF images, rejecting ambiguous output names."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Input is not a directory: {root}")
    found = []
    destinations: set[str] = set()
    directories: set[str] = set()
    for directory, _subdirectories, names in root.walk(on_error=_raise_walk_error):
        for name in names:
            path = directory / name
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            relative = path.relative_to(root)
            for suffix in (".json", ".manifest.json"):
                output = relative.with_name(relative.name + suffix)
                destination = output.as_posix().casefold()
                parents = {parent.as_posix().casefold() for parent in output.parents}
                if (
                    destination in destinations
                    or destination in directories
                    or parents & destinations
                ):
                    raise ValueError(f"Conflicting output name: {relative}")
                destinations.add(destination)
                directories.update(parents)
            found.append(ImageSpec(path, relative))
    return sorted(found, key=lambda image: image.relative_path.as_posix())

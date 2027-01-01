"""Standalone viewer for scan images and their ALTO XML boxes."""

from __future__ import annotations

import argparse
import json
import mimetypes
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
from xml.etree import ElementTree as ET

APP_DIR = Path(__file__).resolve().parent
FALLBACK_TAG = "paragraph-fallback"
Box = list[float]


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child(element: ET.Element, name: str) -> ET.Element | None:
    return next(
        (node for node in element if _local_name(node.tag) == name),
        None,
    )


def _find(element: ET.Element, name: str) -> ET.Element | None:
    return next(
        (node for node in element.iter() if _local_name(node.tag) == name),
        None,
    )


def _box(element: ET.Element) -> Box:
    try:
        return [
            float(element.attrib["HPOS"]),
            float(element.attrib["VPOS"]),
            float(element.attrib["WIDTH"]),
            float(element.attrib["HEIGHT"]),
        ]
    except KeyError as error:
        raise ValueError(f"Missing box attribute {error}") from error


def _collect_blocks(print_space: ET.Element) -> list[ET.Element]:
    blocks: list[ET.Element] = []
    for node in print_space:
        name = _local_name(node.tag)
        if name == "TextBlock":
            blocks.append(node)
        elif name == "ComposedBlock":
            nested = [child for child in node if _local_name(child.tag) == "TextBlock"]
            blocks.extend(nested or [node])
    return blocks


def _parse_words(block: ET.Element) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for node in block.iter():
        if _local_name(node.tag) != "String":
            continue
        text = node.get("CONTENT", "")
        if not text:
            continue
        words.append(
            {
                "text": text,
                "box": _box(node),
                "fallback": node.get("TAGREFS") == FALLBACK_TAG,
            }
        )
    return words


def parse_alto(path: Path) -> dict[str, Any]:
    """Parse one ALTO page into paragraph boxes, words and its scan filename."""
    root = ET.parse(path).getroot()
    page = _find(root, "Page")
    print_space = _find(root, "PrintSpace")
    source = _find(root, "sourceImageInformation")
    filename = _child(source, "fileName") if source is not None else None
    if page is None or print_space is None or filename is None or not filename.text:
        raise ValueError(f"Incomplete ALTO page in {path.name}")
    return {
        "width": float(page.attrib["WIDTH"]),
        "height": float(page.attrib["HEIGHT"]),
        "source_image": filename.text.strip(),
        "blocks": [
            {"box": _box(block), "words": _parse_words(block)}
            for block in _collect_blocks(print_space)
        ],
    }


class Visualizer:
    """Index ALTO files and lazily resolve their scans and page data."""

    def __init__(self, images_root: Path, alto_root: Path) -> None:
        """Validate both roots and index the ALTO XML files."""
        self.images_root = images_root.resolve()
        self.alto_root = alto_root.resolve()
        if not self.images_root.is_dir():
            raise ValueError(f"Image directory not found: {images_root}")
        if not self.alto_root.is_dir():
            raise ValueError(f"ALTO directory not found: {alto_root}")
        paths = [
            path
            for path in self.alto_root.rglob("*")
            if path.is_file() and path.suffix.lower() == ".xml"
        ]
        self._paths = {
            path.relative_to(self.alto_root).as_posix(): path for path in sorted(paths)
        }
        self._cache: dict[str, tuple[dict[str, Any], Path]] = {}

    @property
    def page_ids(self) -> list[str]:
        """Return ALTO paths relative to the ALTO root, sorted."""
        return list(self._paths)

    def _resolve_image(self, page_id: str, source_name: str) -> Path:
        source = Path(source_name)
        if source.is_absolute() or ".." in source.parts:
            raise ValueError(f"Invalid source image name: {source_name}")
        return self.images_root / Path(page_id).parent / source

    def _load(self, page_id: str) -> tuple[dict[str, Any], Path]:
        cached = self._cache.get(page_id)
        if cached is not None:
            return cached
        xml_path = self._paths.get(page_id)
        if xml_path is None:
            raise KeyError(page_id)
        data = parse_alto(xml_path)
        image_path = self._resolve_image(page_id, data.pop("source_image"))
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found for {page_id}")
        self._cache[page_id] = (data, image_path)
        return data, image_path

    def page(self, page_id: str) -> dict[str, Any]:
        """Return dimensions, blocks and words for one indexed page."""
        return self._load(page_id)[0]

    def image_path(self, page_id: str) -> Path:
        """Return the scan path matched to one indexed ALTO page."""
        return self._load(page_id)[1]


class _Handler(BaseHTTPRequestHandler):
    def __init__(self, *args: Any, visualizer: Visualizer, **kwargs: Any) -> None:
        self.visualizer = visualizer
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/":
            self._send_file(APP_DIR / "templates" / "index.html")
        elif url.path.startswith("/static/"):
            static_dir = (APP_DIR / "static").resolve()
            relative = unquote(url.path.removeprefix("/static/"))
            path = (static_dir / relative).resolve()
            if not path.is_relative_to(static_dir) or not path.is_file():
                self._send_json({"error": "Not found"}, 404)
                return
            self._send_file(path)
        elif url.path == "/api/pages":
            self._send_json(self.visualizer.page_ids)
        elif url.path in ("/api/page", "/api/image"):
            page_id = parse_qs(url.query).get("path", [""])[0]
            try:
                if url.path == "/api/page":
                    self._send_json(self.visualizer.page(page_id))
                else:
                    self._send_file(self.visualizer.image_path(page_id))
            except KeyError:
                self._send_json({"error": f"Page not found: {page_id}"}, 404)
            except (OSError, ET.ParseError, ValueError) as error:
                self._send_json({"error": str(error)}, 404)
        else:
            self._send_json({"error": "Not found"}, 404)

    def _send_json(self, value: Any, status: int = 200) -> None:
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        body = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if content_type.startswith("text/"):
            content_type += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    """Run the local visualizer server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images", type=Path, required=True, help="Root directory of page scans."
    )
    parser.add_argument(
        "--alto", type=Path, required=True, help="Root directory of ALTO XML files."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        visualizer = Visualizer(args.images, args.alto)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
    server = ThreadingHTTPServer(
        (args.host, args.port), partial(_Handler, visualizer=visualizer)
    )
    print(
        f"Serving {len(visualizer.page_ids)} pages at http://{args.host}:{args.port}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

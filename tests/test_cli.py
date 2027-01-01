"""Exercise the installed CLI against a local OpenAI-compatible HTTP server."""

import base64
import json
import subprocess
import sys
import sysconfig
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from ocr_toolkit.cli import alto_main, ocr_main
from ocr_toolkit.models.result import ParseResult


@pytest.fixture
def inference_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        """Serve deterministic model responses using the submitted image."""

        def do_POST(self):
            """Return recognized text or a malformed response for white images."""
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(payload)
            url = payload["messages"][0]["content"][0]["image_url"]["url"]
            with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
                pixel = image.getpixel((0, 0))
                assert isinstance(pixel, tuple)
                content = (
                    json.dumps(
                        [
                            {
                                "bbox": [0, 0, image.width, image.height],
                                "category": "Text",
                                "text": "Recognized text",
                            }
                        ]
                    )
                    if pixel[0] < 200
                    else "invalid response"
                )
            response = json.dumps(
                {
                    "id": "batch-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": payload["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "total_tokens": 7,
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, format: str, *args: object) -> None:
            """Keep test output focused on assertions."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_cli_generates_json_reports_partial_failure_and_resumes(
    tmp_path, inference_server
):
    endpoint, requests = inference_server
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    (inputs / "volume").mkdir(parents=True)
    for name, color in (("good.png", "black"), ("filtered.png", "white")):
        with Image.new("RGB", (80, 60), color) as image:
            image.save(inputs / "volume" / name)
    (inputs / "bad.jpg").write_text("invalid image")
    executable = Path(sysconfig.get_path("scripts")) / (
        "ocr.exe" if sys.platform == "win32" else "ocr"
    )
    command = [
        str(executable),
        "--input",
        str(inputs),
        "--output",
        str(outputs),
        "--server-url",
        endpoint,
        "--served-model-name",
        "custom-alias",
        "--infer-concurrency",
        "2",
        "--max-retries",
        "0",
        "--on-oversize",
        "downscale",
        "--max-pixels",
        "3136",
    ]
    run = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=30
    )
    assert run.returncode == 1, run.stderr
    summary = json.loads(run.stdout)
    assert (summary["total"], summary["succeeded"], summary["failed"]) == (3, 1, 2)
    assert (summary["prompt_tokens"], summary["completion_tokens"]) == (6, 8)
    assert len(requests) == 2
    assert {request["model"] for request in requests} == {"custom-alias"}
    result = ParseResult.from_json((outputs / "volume/good.png.json").read_text())
    assert result.cells is not None
    assert result.cells[0]["text"] == "Recognized text"
    assert result.cells[0]["bbox"] == [0, 0, 80, 60]
    resumed = subprocess.run(
        command + ["--resume", "any"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert resumed.returncode == 1
    summary = json.loads(resumed.stdout)
    assert summary["resumed"] == 2
    assert summary["failed"] == 1
    assert len(requests) == 2


@pytest.mark.parametrize(
    "arguments", [["--infer-concurrency", "0"], ["--temperature", "nan"]]
)
def test_invalid_batch_settings_fail_before_creating_output(tmp_path, arguments):
    output = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        ocr_main(["--input", str(tmp_path), "--output", str(output), *arguments])
    assert error.value.code == 2
    assert not output.exists()


def test_alto_cli_parallel_resume_and_verbose(tmp_path):
    source, output = tmp_path / "ocr", tmp_path / "alto"
    source.mkdir()
    for name, filtered in (("good", False), ("skipped", True)):
        page = ParseResult(
            cells=None if filtered else [],
            raw_response="",
            filtered=filtered,
            finish_reason="stop",
            page_width=80,
            page_height=60,
        )
        (source / f"{name}.json").write_text(page.to_json())
    executable = Path(sysconfig.get_path("scripts")) / (
        "alto.exe" if sys.platform == "win32" else "alto"
    )
    command = [
        str(executable),
        "--input",
        str(source),
        "--output",
        str(output),
        "--workers",
        "2",
        "--verbose",
    ]
    run = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=30
    )
    assert run.returncode == 0, run.stderr
    counts = json.loads(run.stdout)
    assert counts["exported"] == counts["skipped"] == 1
    assert "skipped due to failed or truncated OCR" in run.stderr

    resumed = subprocess.run(
        command + ["--resume"], cwd=tmp_path, capture_output=True, text=True, timeout=30
    )
    assert resumed.returncode == 0, resumed.stderr
    counts = json.loads(resumed.stdout)
    assert counts["resumed"] == counts["skipped"] == 1
    assert counts["exported"] == 0


@pytest.mark.parametrize(
    "arguments", [["--workers", "0"], ["--cuda-memory-limit-mib", "2750"]]
)
def test_invalid_alto_worker_settings_fail_before_creating_output(tmp_path, arguments):
    output = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        alto_main(["--input", str(tmp_path), "--output", str(output), *arguments])
    assert error.value.code == 2
    assert not output.exists()

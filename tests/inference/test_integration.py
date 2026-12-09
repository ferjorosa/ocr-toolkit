"""Exercise image parsing and the OpenAI SDK against a mocked HTTP server."""

import json

import httpx
from PIL import Image

from ocr_toolkit import ParseResult, create_parser, get_model
from ocr_toolkit.inference import VLLMClient
from ocr_toolkit.models.dots_mocr.resize import smart_resize


async def test_registered_model_to_versioned_json_through_sdk(monkeypatch):
    requests = []
    height, width = smart_resize(60, 80)

    async def respond(request):
        requests.append(request)
        cells = [{"bbox": [0, 0, width, height], "category": "Text", "text": "Hello"}]
        return httpx.Response(
            200,
            json={
                "id": "test-completion",
                "object": "chat.completion",
                "created": 0,
                "model": "deployment-alias",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(cells)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )

    original_client = httpx.AsyncClient
    clients = []

    class MockHTTPClient(original_client):
        """HTTP client backed by the in-process inference server."""

        def __init__(self, **kwargs):
            """Attach the mock transport and retain the real client lifecycle."""
            super().__init__(transport=httpx.MockTransport(respond), **kwargs)
            clients.append(self)

    monkeypatch.setattr(
        "ocr_toolkit.inference.client.httpx.AsyncClient", MockHTTPClient
    )
    assert get_model("dots.mocr").default_model == "rednote-hilab/dots.mocr"
    async with VLLMClient(
        model="deployment-alias", api_key="test", timeout=5
    ) as client:
        async with create_parser("dots.mocr", client) as parser:
            with Image.new("RGB", (80, 60)) as image:
                result = await parser.parse(image)
                assert image.getpixel((0, 0)) == (0, 0, 0)
    assert clients[0].is_closed
    request = requests[0]
    assert json.loads(request.content)["model"] == "deployment-alias"
    assert request.extensions["timeout"] == httpx.Timeout(5).as_dict()
    assert not result.filtered
    assert result.cells is not None
    assert result.cells[0]["bbox"] == [0, 0, 80, 60]
    assert result.model_id == "dots.mocr"
    assert ParseResult.from_json(result.to_json()) == result


async def test_resume_configuration_hashes_endpoint_and_excludes_credentials():
    async with VLLMClient(
        base_url="http://user:password@localhost:8000/v1?token=secret",
        model="custom-alias",
        api_key="private-api-key",
    ) as client:
        settings = client.configuration()
        serialized = json.dumps(settings)
        assert settings["model"] == "custom-alias"
        endpoint_hash = settings["server_url_sha256"]
        assert isinstance(endpoint_hash, str)
        assert len(endpoint_hash) == 64
        assert "password" not in serialized
        assert "secret" not in serialized
        assert "private-api-key" not in serialized

import json
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from review_server import create_server
from review_service import ReviewService

GEM = Path("assets/mod/textures/item/gem.png")


@pytest.fixture
def api(tmp_path: Path) -> Iterator[str]:
    source = tmp_path / "gem.png"
    Image.new("RGBA", (16, 16), (90, 60, 30, 255)).save(source)
    service = ReviewService(
        {GEM: source}, tmp_path / "pack", tmp_path / "candidates",
        lambda *_, **__: Image.new("RGBA", (64, 64), (30, 90, 60, 255)), resolution=64,
    )
    server = create_server(service, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def call(url: str, body: dict | None = None) -> tuple[int, bytes, str]:
    request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read(), response.headers["Content-Type"]
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers["Content-Type"]


def test_lists_textures_as_json(api: str) -> None:
    status, body, kind = call(f"{api}/api/textures?category=item&page=1&size=10")

    assert status == 200 and kind.startswith("application/json")
    listing = json.loads(body)
    assert listing["total"] == 1 and listing["items"][0]["path"] == GEM.as_posix()


def test_serves_the_source_image_as_png(api: str) -> None:
    status, body, kind = call(f"{api}/api/image/source?path={GEM.as_posix()}")

    assert status == 200 and kind == "image/png" and body.startswith(b"\x89PNG")


def test_regenerate_then_accept_through_the_api(api: str) -> None:
    status, body, _ = call(f"{api}/api/regenerate", {"path": GEM.as_posix(), "seed": 9})
    assert status == 200 and json.loads(body) == {"seed": 9}
    assert call(f"{api}/api/image/candidate?path={GEM.as_posix()}&seed=9")[0] == 200
    assert call(f"{api}/api/image/generated?path={GEM.as_posix()}")[0] == 404

    assert call(f"{api}/api/accept", {"path": GEM.as_posix(), "seed": 9})[0] == 200

    assert call(f"{api}/api/image/generated?path={GEM.as_posix()}")[0] == 200


def test_errors_map_to_http_status_codes(api: str) -> None:
    assert call(f"{api}/api/image/source?path=../../etc/passwd")[0] == 404
    assert call(f"{api}/api/image/nonsense?path={GEM.as_posix()}")[0] == 400
    assert call(f"{api}/api/regenerate", {"seed": 1})[0] == 400  # no path
    assert call(f"{api}/api/regenerate", {"path": GEM.as_posix(), "seed": "abc"})[0] == 400
    assert call(f"{api}/api/unknown")[0] == 404

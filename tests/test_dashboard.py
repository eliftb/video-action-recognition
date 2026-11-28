"""The dashboard API answers without model weights, a GPU or a camera."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from dashboard.server import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    # No `with`: the startup hook (sample download, model loading) does not run.
    return TestClient(create_app(device="cpu"))


def test_page_and_scripts_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "app.js" in page.text
    for name in ("app.js", "charts.js", "i18n.js", "content.js", "style.css"):
        res = client.get(f"/{name}")
        assert res.status_code == 200 and res.headers["cache-control"] == "no-cache"


def test_model_specs(client):
    models = client.get("/api/models").json()
    assert [m["key"] for m in models][:4] == ["slowfast", "videomae", "timesformer", "i3d"]
    sf = models[0]
    assert sf["input_shape"].startswith("slow (1, 3, 8, 256, 256)")
    assert models[-1]["k400_top1"] is None          # the K600 model has no K400 score


def test_classes_and_status(client):
    assert len(client.get("/api/classes").json()["classes"]) == 400
    status = client.get("/api/status").json()
    assert status["ready"] is False and status["device"] == "cpu"


def test_evaluation_video_paths_stay_inside_the_folder(client):
    for bad in ("../../etc/passwd", "/etc/passwd", "a/../../b.mp4", "x.mp4"):
        assert client.get("/api/kinetics/video", params={"path": bad}).status_code == 403

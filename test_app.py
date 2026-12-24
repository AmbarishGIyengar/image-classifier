from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module

client = TestClient(app_module.app)


class FakeModel:
    names = {0: "person"}

    def __call__(self, img):
        boxes = SimpleNamespace(xyxy=[[1, 2, 3, 4]], cls=[0], conf=[0.9])
        return [SimpleNamespace(boxes=boxes)]


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(app_module, "get_model", lambda: FakeModel())


def post(data):
    return client.post("/detect", files={"file": ("image.png", data, "image/png")})


def png():
    return cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()


def test_model_is_not_loaded_at_startup():
    assert client.get("/health/").json() == {"status": "ok"}
    assert app_module.get_model.cache_info().currsize == 0


def test_detect(fake_model):
    res = post(png())
    assert res.status_code == 200
    assert res.json() == {"detections": [{"class": "person", "confidence": 0.9, "box": [1, 2, 3, 4]}]}


def test_rejects_bad_files(fake_model, monkeypatch):
    assert post(b"not an image").status_code == 400
    assert post(b"").status_code == 400
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 10)
    assert post(png()).status_code == 413


def test_error_details_stay_on_the_server(monkeypatch):
    def broken():
        raise RuntimeError("secret path /srv/model")

    monkeypatch.setattr(app_module, "get_model", broken)
    res = post(png())
    assert res.status_code == 500
    assert "secret" not in res.text

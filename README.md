# Object Detection API

A REST API that finds objects in an uploaded image, built with FastAPI and a pretrained YOLOv8 nano model (`yolov8n.pt`). The model is used as published by Ultralytics; it was not trained or fine-tuned here.

## Run it

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://127.0.0.1:8000/docs to try it in the browser. The model weights download on the first detection.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| POST | `/detect` | Takes an image (form field `file`, up to 10 MB) and returns the detected objects |
| GET | `/health/` | Returns `{"status": "ok"}` |

```bash
curl -F "file=@street.jpg" http://127.0.0.1:8000/detect
```

Response format (example values):

```json
{
  "detections": [
    {"class": "person", "confidence": 0.98, "box": [100.5, 200.2, 300.3, 500.7]}
  ]
}
```

`box` is `[x1, y1, x2, y2]` in pixels: the top-left and bottom-right corners.

| Status | Meaning |
|---|---|
| 400 | The file is empty or isn't a valid image |
| 413 | The file is larger than 10 MB |
| 500 | Detection failed; details are in the server log |

## How it works

- The model loads on the first detection and is then reused, so the server starts quickly.
- Detection runs in a worker thread, so a slow image doesn't block other requests.

## Tests

```bash
pytest
```

The tests use a stand-in model, so they don't download any weights.

## Next steps

- Return the image with the boxes drawn on it
- Add authentication and rate limiting
- Package it with Docker

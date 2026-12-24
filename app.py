import logging
from functools import lru_cache

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(title="Object Detection API")


@lru_cache(maxsize=1)
def get_model():
    """Load YOLOv8 on the first detection, then reuse it."""
    from ultralytics import YOLO

    return YOLO("yolov8n.pt")


# A plain `def`, so FastAPI runs it in a worker thread and slow inference
# doesn't block other requests such as /health/.
@app.post("/detect")
def detect_objects(file: UploadFile = File(...)):
    image_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB")
    if not image_bytes:
        raise HTTPException(status_code=400, detail="File is empty")

    try:
        img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    if img is None:
        raise HTTPException(status_code=400, detail="File is not a valid image")

    try:
        model = get_model()
        boxes = model(img)[0].boxes
        detections = [
            {
                "class": model.names[int(cls)],
                "confidence": float(conf),
                "box": [float(v) for v in box],
            }
            for box, cls, conf in zip(boxes.xyxy, boxes.cls, boxes.conf)
        ]
    except Exception:
        # Full details go to the server log, not to the client
        logger.exception("Detection failed")
        raise HTTPException(status_code=500, detail="Detection failed")

    return {"detections": detections}


@app.get("/health/")
def health_check():
    return {"status": "ok"}

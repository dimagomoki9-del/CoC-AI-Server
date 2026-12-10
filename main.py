
import os
import secrets
from io import BytesIO

from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from PIL import Image
from ultralytics import YOLO

app = FastAPI(title="CoC Strategy Helper AI")

API_KEY = os.environ.get("API_KEY", "")
MODEL_PATH = os.environ.get("MODEL_PATH", "best.pt")

if not API_KEY:
    raise RuntimeError("Set API_KEY environment variable")

if not os.path.exists(MODEL_PATH):
    raise RuntimeError("Model file best.pt was not found")

model = YOLO(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    x_api_key: str = Header(default="")
):
    if not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")

    if image.content_type not in ("image/png", "image/jpeg"):
        raise HTTPException(status_code=415, detail="Only PNG and JPEG are supported")

    raw = await image.read(12 * 1024 * 1024 + 1)

    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image is too large")

    try:
        picture = Image.open(BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image")

    width, height = picture.size

    results = model.predict(
        source=picture,
        imgsz=960,
        conf=0.35,
        verbose=False
    )

    detections = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append({
                "class_id": class_id,
                "label": str(model.names[class_id]),
                "confidence": round(confidence, 4),
                "box": {
                    "x1": round(x1 / width, 5),
                    "y1": round(y1 / height, 5),
                    "x2": round(x2 / width, 5),
                    "y2": round(y2 / height, 5)
                }
            })

    return {
        "success": True,
        "image_width": width,
        "image_height": height,
        "count": len(detections),
        "detections": detections
    }

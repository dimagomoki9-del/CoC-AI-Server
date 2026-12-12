import os
import secrets
from io import BytesIO

from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from PIL import Image, UnidentifiedImageError

app = FastAPI(title="CoC Strategy Helper AI", version="0.1.0")

API_KEY = os.environ.get("API_KEY", "")
MAX_IMAGE_BYTES = 12 * 1024 * 1024


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "CoC Strategy Helper AI",
        "vision_ai_configured": False,
        "message": "Server is running; vision AI provider is not connected yet."
    }


@app.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    x_api_key: str = Header(default="")
):
    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Server API_KEY is not configured."
        )

    if not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")

    if image.content_type not in ("image/png", "image/jpeg", "image/webp"):
        raise HTTPException(
            status_code=415,
            detail="Only PNG, JPEG and WebP images are supported."
        )

    raw = await image.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large.")

    try:
        picture = Image.open(BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Invalid image file.")

    return {
        "success": False,
        "status": "ai_not_configured",
        "image_width": picture.width,
        "image_height": picture.height,
        "message": "Image received successfully. Connect a vision AI provider to analyze the base."
    }

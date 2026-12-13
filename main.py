import os
import json
import base64
from io import BytesIO

import httpx
import firebase_admin
from firebase_admin import auth, credentials
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from PIL import Image, UnidentifiedImageError

app = FastAPI(title="CoC Strategy Helper AI", version="0.3.0")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
FIREBASE_SERVICE_ACCOUNT_JSON = os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "")
MAX_IMAGE_BYTES = 12 * 1024 * 1024

firebase_app = None
firebase_config_error = None

if FIREBASE_SERVICE_ACCOUNT_JSON:
    try:
        service_account_info = json.loads(FIREBASE_SERVICE_ACCOUNT_JSON)
        firebase_credential = credentials.Certificate(service_account_info)
        firebase_app = firebase_admin.initialize_app(firebase_credential)
    except Exception:
        firebase_config_error = "Firebase Admin credentials could not be initialized."


PROMPT = """
You are an assistant for Clash of Clans strategy. Analyze this game base screenshot.
Give a careful, practical strategy recommendation, not game automation.
Identify visible defenses and key buildings only when reasonably certain.
Explain likely defensive strengths, possible weak approaches, and a sensible
attack plan at a high level. Do not invent troop levels, building levels,
hidden traps, or buildings that cannot be seen. If the Town Hall level or
important structures are unclear, say so and ask for a clearer screenshot.
Organize the answer in Ukrainian with headings:
1. Що видно на базі
2. Сильні сторони захисту
3. Можливі слабкі місця
4. Рекомендований план атаки
5. Що варто перевірити вручну
Mention that this is an AI estimate and the player should verify details in-game.
"""


@app.get("/")
def root():
    return {"service": "CoC Strategy Helper AI", "status": "online", "health": "/health"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "CoC Strategy Helper AI",
        "vision_ai_configured": bool(GEMINI_API_KEY),
        "vision_model": GEMINI_MODEL if GEMINI_API_KEY else None,
        "firebase_auth_configured": firebase_app is not None,
        "message": "Vision AI and Firebase authentication are ready."
        if GEMINI_API_KEY and firebase_app
        else "Server is running; configure missing server environment variables."
    }


def verify_firebase_token(authorization: str) -> dict:
    if firebase_app is None:
        raise HTTPException(
            status_code=503,
            detail="Firebase authentication is not configured on the server."
        )
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Firebase ID token.")
    token = authorization[7:].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Missing Firebase ID token.")
    try:
        return auth.verify_id_token(token, app=firebase_app, check_revoked=True)
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired Firebase ID token.")


@app.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    authorization: str = Header(default="")
):
    decoded_token = verify_firebase_token(authorization)

    mime = image.content_type or ""
    if mime not in ("image/png", "image/jpeg", "image/webp"):
        raise HTTPException(status_code=415, detail="Only PNG, JPEG and WebP images are supported.")

    raw = await image.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large.")

    try:
        picture = Image.open(BytesIO(raw))
        picture.verify()
        picture = Image.open(BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Invalid image file.")

    if not GEMINI_API_KEY:
        return {
            "success": False,
            "status": "ai_not_configured",
            "image_width": picture.width,
            "image_height": picture.height,
            "message": "Image received successfully. Add GEMINI_API_KEY in Render to enable analysis."
        }

    encoded = base64.b64encode(raw).decode("ascii")
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        + GEMINI_MODEL + ":generateContent"
    )
    payload = {
        "contents": [{
            "parts": [
                {"text": PROMPT},
                {"inline_data": {"mime_type": mime, "data": encoded}}
            ]
        }],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1400}
    }

    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.post(
                url,
                params={"key": GEMINI_API_KEY},
                json=payload
            )
        if response.status_code >= 400:
            raise HTTPException(
                status_code=502,
                detail="Vision AI provider returned an error. Check the Render API key and model configuration."
            )
        data = response.json()
        candidates = data.get("candidates", [])
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        answer = "\n".join(p.get("text", "") for p in parts if p.get("text"))
        if not answer:
            raise HTTPException(status_code=502, detail="Vision AI returned an empty analysis.")
        return {
            "success": True,
            "status": "analyzed",
            "image_width": picture.width,
            "image_height": picture.height,
            "model": GEMINI_MODEL,
            "analysis": answer
        }
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Vision AI request timed out. Please try again.")
    except httpx.RequestError:
        raise HTTPException(status_code=502, detail="Could not connect to the vision AI provider.")

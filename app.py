import asyncio
import base64
import gc
import os
import re
import secrets
import time
import urllib.parse
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Optional

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response
from pydantic import BaseModel, Field

# =========================
# Configuration (Env Overridable)
# =========================
MAX_CONCURRENT_JOBS = max(1, int(os.getenv("MAX_CONCURRENT_JOBS", "2")))
REQUEST_TIMEOUT_SECONDS = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "75"))
DEFAULT_COOLDOWN_SECONDS = int(os.getenv("COOLDOWN_SECONDS", "60"))
API_KEY = os.getenv("API_KEY", "").strip()

# Provider 1: Cloudflare Workers AI (Primary — Fast FLUX on your own free daily quota)
# Single account: CF_ACCOUNT_ID + CF_API_TOKEN
# Multi-account pool (comma-separated): CF_ACCOUNTS="accId1:token1,accId2:token2"
CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID", "").strip()
CF_API_TOKEN = os.getenv("CF_API_TOKEN", "").strip()
CF_ACCOUNTS_RAW = os.getenv("CF_ACCOUNTS", "").strip()
CF_MODEL = os.getenv("CF_MODEL", "@cf/black-forest-labs/flux-1-schnell").strip()
CF_STEPS = max(1, min(8, int(os.getenv("CF_STEPS", "4"))))
CF_SEND_DIMENSIONS = os.getenv("CF_SEND_DIMENSIONS", "false").strip().lower() == "true"

# Provider 2: Custom OpenAI-Compatible Image API (Future-Proof: Together, Fireworks, Nvidia, etc.)
CUSTOM_IMAGE_URL = os.getenv("CUSTOM_IMAGE_URL", "").strip()
CUSTOM_IMAGE_KEYS_RAW = os.getenv("CUSTOM_IMAGE_KEYS", os.getenv("CUSTOM_IMAGE_KEY", "")).strip()
CUSTOM_IMAGE_MODEL = os.getenv("CUSTOM_IMAGE_MODEL", "").strip()

# Provider 3: Hugging Face Inference Router (Optional Backup — set any active HF_MODEL)
HF_TOKENS_RAW = os.getenv("HF_TOKENS", os.getenv("HF_TOKEN", "")).strip()
HF_MODEL = os.getenv("HF_MODEL", "").strip()

# Provider 4: Pollinations (Keyed pool + optional keyless fallback)
POLLINATIONS_KEYS_RAW = os.getenv("POLLINATIONS_API_KEYS", os.getenv("POLLINATIONS_API_KEY", "")).strip()
POLLINATIONS_MODEL = os.getenv("POLLINATIONS_MODEL", "flux").strip()
ALLOW_KEYLESS_POLLINATIONS = os.getenv("ALLOW_KEYLESS_POLLINATIONS", "true").strip().lower() == "true"

ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "9:16": (720, 1280),
    "16:9": (1280, 720),
    "1:1": (1024, 1024),
}


@dataclass
class ProviderSlot:
    slot_id: str
    provider: str
    model: str
    credential: str
    account_id: str = ""
    cooldown_until: float = 0.0


SLOTS: list[ProviderSlot] = []
ROUND_ROBIN_INDEX: dict[str, int] = {}
render_semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
http_client: Optional[httpx.AsyncClient] = None


# =========================
# Provider Pool Builder & Validation Helpers
# =========================
def _split_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def build_provider_slots() -> list[ProviderSlot]:
    slots: list[ProviderSlot] = []

    # 1. Cloudflare Workers AI pool
    cf_pairs: list[tuple[str, str]] = []
    if CF_ACCOUNTS_RAW:
        for entry in _split_csv(CF_ACCOUNTS_RAW):
            if ":" in entry:
                acc_id, tok = entry.split(":", 1)
                if acc_id.strip() and tok.strip():
                    cf_pairs.append((acc_id.strip(), tok.strip()))
    if CF_ACCOUNT_ID and CF_API_TOKEN:
        pair = (CF_ACCOUNT_ID, CF_API_TOKEN)
        if pair not in cf_pairs:
            cf_pairs.insert(0, pair)

    for idx, (acc_id, tok) in enumerate(cf_pairs, start=1):
        slots.append(
            ProviderSlot(
                slot_id=f"cloudflare_{idx}",
                provider="cloudflare",
                model=CF_MODEL,
                credential=tok,
                account_id=acc_id,
            )
        )

    # 2. Custom OpenAI-compatible provider pool
    if CUSTOM_IMAGE_URL:
        custom_keys = _split_csv(CUSTOM_IMAGE_KEYS_RAW) or [""]
        for idx, key in enumerate(custom_keys, start=1):
            slots.append(
                ProviderSlot(
                    slot_id=f"custom_{idx}",
                    provider="custom",
                    model=CUSTOM_IMAGE_MODEL or "default",
                    credential=key,
                )
            )

    # 3. Hugging Face Router pool (active only when both HF_MODEL and HF_TOKENS are configured)
    if HF_MODEL and HF_TOKENS_RAW:
        for idx, tok in enumerate(_split_csv(HF_TOKENS_RAW), start=1):
            slots.append(
                ProviderSlot(
                    slot_id=f"huggingface_{idx}",
                    provider="huggingface",
                    model=HF_MODEL,
                    credential=tok,
                )
            )

    # 4. Pollinations keyed pool
    for idx, key in enumerate(_split_csv(POLLINATIONS_KEYS_RAW), start=1):
        slots.append(
            ProviderSlot(
                slot_id=f"pollinations_key_{idx}",
                provider="pollinations",
                model=POLLINATIONS_MODEL,
                credential=key,
            )
        )

    # 5. Pollinations keyless fallback (if enabled)
    if ALLOW_KEYLESS_POLLINATIONS:
        slots.append(
            ProviderSlot(
                slot_id="pollinations_free",
                provider="pollinations",
                model=POLLINATIONS_MODEL,
                credential="",
            )
        )

    return slots


def detect_image_mime(data: bytes) -> Optional[str]:
    if len(data) < 64:
        return None
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def parse_retry_seconds(text: str, headers: httpx.Headers) -> int:
    retry_after = headers.get("retry-after")
    if retry_after and retry_after.isdigit():
        return max(10, min(300, int(retry_after)))
    match = re.search(r"retry after\s*(\d+)\s*s", text, flags=re.IGNORECASE)
    if match:
        return max(10, min(300, int(match.group(1)) + 3))
    return DEFAULT_COOLDOWN_SECONDS


def select_ordered_slots(requested_provider: str) -> list[ProviderSlot]:
    now = time.time()
    req = requested_provider.strip().lower()

    candidates = [
        slot for slot in SLOTS
        if req in {"", "auto"} or slot.provider == req
    ]
    if not candidates:
        return []

    # Group by provider order while round-robin rotating keys within each provider
    provider_order: list[str] = []
    grouped: dict[str, list[ProviderSlot]] = {}
    for slot in candidates:
        if slot.provider not in grouped:
            provider_order.append(slot.provider)
            grouped[slot.provider] = []
        grouped[slot.provider].append(slot)

    ready_slots: list[ProviderSlot] = []
    cooling_slots: list[ProviderSlot] = []

    for prov in provider_order:
        prov_slots = grouped[prov]
        offset = ROUND_ROBIN_INDEX.get(prov, 0) % len(prov_slots)
        rotated = prov_slots[offset:] + prov_slots[:offset]
        ROUND_ROBIN_INDEX[prov] = (offset + 1) % len(prov_slots)

        for s in rotated:
            if s.cooldown_until <= now:
                ready_slots.append(s)
            else:
                cooling_slots.append(s)

    cooling_slots.sort(key=lambda s: s.cooldown_until)
    return ready_slots + cooling_slots


# =========================
# Lifespan & FastAPI App
# =========================
@asynccontextmanager
async def lifespan(_: FastAPI):
    global SLOTS, http_client
    SLOTS = build_provider_slots()
    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS, connect=20.0),
        follow_redirects=True,
        limits=httpx.Limits(max_connections=10, max_keepalive_connections=4),
    )
    summary = [f"{s.slot_id}({s.model})" for s in SLOTS]
    print(f"✅ Universal Image Router Ready (512MB RAM Mode) | Slots: {summary}")
    try:
        yield
    finally:
        if http_client is not None:
            await http_client.aclose()


app = FastAPI(
    title="Universal Multi-Provider AI Image Router Worker",
    version="1.0.0",
    lifespan=lifespan,
)


# =========================
# Optional API Key Security
# =========================
def verify_optional_api_key(
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> None:
    if not API_KEY:
        return

    candidate = (x_api_key or "").strip()
    if not candidate and authorization and authorization.lower().startswith("bearer "):
        candidate = authorization[7:].strip()

    if not candidate or not secrets.compare_digest(candidate, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


# =========================
# Request Schema
# =========================
class ImageRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=1500, description="Detailed English visual prompt")
    aspect_ratio: str = Field(default="9:16", description="9:16, 16:9, or 1:1")
    width: Optional[int] = Field(default=None, ge=256, le=1536)
    height: Optional[int] = Field(default=None, ge=256, le=1536)
    seed: Optional[int] = Field(default=None, ge=0)
    provider: str = Field(default="auto", description="auto, cloudflare, custom, huggingface, or pollinations")


# =========================
# Provider Adapters
# =========================
async def call_cloudflare(slot: ProviderSlot, prompt: str, width: int, height: int) -> tuple[bytes, str]:
    assert http_client is not None
    url = f"https://api.cloudflare.com/client/v4/accounts/{slot.account_id}/ai/run/{slot.model}"
    headers = {
        "Authorization": f"Bearer {slot.credential}",
        "Content-Type": "application/json",
    }

    payload: dict[str, Any] = {"prompt": prompt}
    if "flux" in slot.model.lower():
        payload["steps"] = CF_STEPS
        if CF_SEND_DIMENSIONS:
            payload["width"] = width
            payload["height"] = height
    else:
        payload["width"] = width
        payload["height"] = height

    resp = await http_client.post(url, headers=headers, json=payload)
    if resp.status_code != 200:
        err_text = resp.text[:350]
        if resp.status_code in {402, 429, 503}:
            slot.cooldown_until = time.time() + parse_retry_seconds(err_text, resp.headers)
        raise RuntimeError(f"Cloudflare HTTP {resp.status_code}: {err_text}")

    content_type = resp.headers.get("content-type", "").lower()
    if "application/json" in content_type:
        body = resp.json()
        b64_img = (body.get("result") or {}).get("image")
        if not b64_img:
            raise RuntimeError(f"Cloudflare JSON missing result.image: {str(body)[:250]}")
        img_bytes = base64.b64decode(b64_img)
    else:
        img_bytes = resp.content

    mime = detect_image_mime(img_bytes)
    if not mime:
        raise RuntimeError("Cloudflare returned invalid or non-image payload.")
    return img_bytes, mime


async def call_custom_openai_compatible(slot: ProviderSlot, prompt: str, width: int, height: int) -> tuple[bytes, str]:
    assert http_client is not None
    headers = {"Content-Type": "application/json"}
    if slot.credential:
        headers["Authorization"] = f"Bearer {slot.credential}"

    payload: dict[str, Any] = {
        "prompt": prompt,
        "size": f"{width}x{height}",
        "response_format": "b64_json",
    }
    if slot.model and slot.model != "default":
        payload["model"] = slot.model

    resp = await http_client.post(CUSTOM_IMAGE_URL, headers=headers, json=payload)
    if resp.status_code != 200:
        err_text = resp.text[:350]
        if resp.status_code in {402, 429, 503}:
            slot.cooldown_until = time.time() + parse_retry_seconds(err_text, resp.headers)
        raise RuntimeError(f"Custom API HTTP {resp.status_code}: {err_text}")

    content_type = resp.headers.get("content-type", "").lower()
    if "application/json" in content_type:
        body = resp.json()
        first = (body.get("data") or [{}])[0]
        if first.get("b64_json"):
            img_bytes = base64.b64decode(first["b64_json"])
        elif first.get("url"):
            dl = await http_client.get(first["url"])
            dl.raise_for_status()
            img_bytes = dl.content
        else:
            raise RuntimeError(f"Custom API JSON missing image data: {str(body)[:250]}")
    else:
        img_bytes = resp.content

    mime = detect_image_mime(img_bytes)
    if not mime:
        raise RuntimeError("Custom API returned non-image bytes.")
    return img_bytes, mime


async def call_huggingface(slot: ProviderSlot, prompt: str) -> tuple[bytes, str]:
    assert http_client is not None
    url = f"https://router.huggingface.co/hf-inference/models/{slot.model}"
    headers = {
        "Authorization": f"Bearer {slot.credential}",
        "Accept": "image/jpeg",
        "Content-Type": "application/json",
    }
    resp = await http_client.post(url, headers=headers, json={"inputs": prompt})
    if resp.status_code != 200:
        err_text = resp.text[:350]
        if resp.status_code in {402, 410, 429, 503}:
            slot.cooldown_until = time.time() + (3600 if resp.status_code == 410 else parse_retry_seconds(err_text, resp.headers))
        raise RuntimeError(f"HF HTTP {resp.status_code}: {err_text}")

    mime = detect_image_mime(resp.content)
    if not mime:
        raise RuntimeError("HF returned non-image bytes.")
    return resp.content, mime


async def call_pollinations(slot: ProviderSlot, prompt: str, width: int, height: int, seed: int) -> tuple[bytes, str]:
    assert http_client is not None
    encoded_prompt = urllib.parse.quote(prompt[:600], safe="")
    url = (
        f"https://image.pollinations.ai/prompt/{encoded_prompt}"
        f"?width={width}&height={height}&model={urllib.parse.quote(slot.model)}&nologo=true&seed={seed}"
    )
    headers: dict[str, str] = {"Accept": "image/jpeg"}
    if slot.credential:
        headers["Authorization"] = f"Bearer {slot.credential}"

    resp = await http_client.get(url, headers=headers)
    if resp.status_code != 200:
        err_text = resp.text[:350]
        if resp.status_code in {402, 429, 503}:
            slot.cooldown_until = time.time() + parse_retry_seconds(err_text, resp.headers)
        raise RuntimeError(f"Pollinations HTTP {resp.status_code}: {err_text}")

    mime = detect_image_mime(resp.content)
    if not mime:
        raise RuntimeError("Pollinations returned non-image bytes.")
    return resp.content, mime


async def generate_with_fallback(req: ImageRequest) -> tuple[bytes, str, ProviderSlot]:
    default_w, default_h = ASPECT_DIMENSIONS.get(req.aspect_ratio.strip(), (720, 1280))
    width = req.width or default_w
    height = req.height or default_h
    seed = req.seed if req.seed is not None else int(time.time() * 1000) % 999999
    clean_prompt = re.sub(r"\s+", " ", req.prompt).strip()

    ordered_slots = select_ordered_slots(req.provider)
    if not ordered_slots:
        raise HTTPException(
            status_code=503,
            detail="No image providers configured. Set CF_ACCOUNT_ID + CF_API_TOKEN (recommended) in Render Env Vars.",
        )

    errors: list[str] = []
    async with render_semaphore:
        for slot in ordered_slots:
            try:
                if slot.provider == "cloudflare":
                    img_bytes, mime = await call_cloudflare(slot, clean_prompt, width, height)
                elif slot.provider == "custom":
                    img_bytes, mime = await call_custom_openai_compatible(slot, clean_prompt, width, height)
                elif slot.provider == "huggingface":
                    img_bytes, mime = await call_huggingface(slot, clean_prompt)
                elif slot.provider == "pollinations":
                    img_bytes, mime = await call_pollinations(slot, clean_prompt, width, height, seed)
                else:
                    continue

                print(f"🖼️ Generated via {slot.slot_id} ({len(img_bytes) // 1024} KB, {mime})")
                return img_bytes, mime, slot
            except Exception as exc:
                msg = f"{slot.slot_id}: {str(exc)[:180]}"
                print(f"⚠️ Provider fallback -> {msg}")
                errors.append(msg)

    raise HTTPException(
        status_code=502,
        detail={"message": "All configured image providers failed.", "errors": errors},
    )


# =========================
# Routes (GET + HEAD Health Probes + POST/GET Image Generation)
# =========================
@app.api_route("/", methods=["GET", "HEAD"])
def home():
    now = time.time()
    return {
        "status": "ok",
        "service": "universal-image-router-worker",
        "ram_profile": "512mb-optimized",
        "active_slots": [
            {
                "slot_id": s.slot_id,
                "provider": s.provider,
                "model": s.model,
                "cooling_down_sec": max(0, int(s.cooldown_until - now)),
            }
            for s in SLOTS
        ],
    }


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    return {"status": "ok", "service": "universal-image-router-worker", "slots": len(SLOTS)}


@app.get("/providers")
def list_providers():
    now = time.time()
    return {
        "count": len(SLOTS),
        "providers": [
            {
                "slot_id": s.slot_id,
                "provider": s.provider,
                "model": s.model,
                "has_key": bool(s.credential),
                "cooling_down_sec": max(0, int(s.cooldown_until - now)),
            }
            for s in SLOTS
        ],
    }


@app.post("/generate-image", dependencies=[Depends(verify_optional_api_key)])
async def generate_image_post(request: ImageRequest):
    img_bytes, mime, slot = await generate_with_fallback(request)
    gc.collect()
    ext = "png" if mime == "image/png" else "webp" if mime == "image/webp" else "jpg"
    return Response(
        content=img_bytes,
        media_type=mime,
        headers={
            "Content-Disposition": f'inline; filename="scene.{ext}"',
            "X-Provider-Used": slot.slot_id,
            "X-Model-Used": slot.model,
        },
    )


@app.get("/generate-image", dependencies=[Depends(verify_optional_api_key)])
async def generate_image_get(
    prompt: str = Query(..., min_length=2, max_length=1000),
    aspect_ratio: str = Query(default="9:16"),
    seed: Optional[int] = Query(default=None),
    provider: str = Query(default="auto"),
):
    req = ImageRequest(prompt=prompt, aspect_ratio=aspect_ratio, seed=seed, provider=provider)
    img_bytes, mime, slot = await generate_with_fallback(req)
    gc.collect()
    return Response(
        content=img_bytes,
        media_type=mime,
        headers={
            "X-Provider-Used": slot.slot_id,
            "X-Model-Used": slot.model,
        },
    )

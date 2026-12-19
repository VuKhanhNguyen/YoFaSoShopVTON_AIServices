"""Cloud VTON Provider Adapters (Genlook chính, FASHN v1.6 dự phòng).

Mọi provider đều nhận cùng một hợp đồng đầu vào chuẩn hóa và trả về (PIL.Image, metadata),
nhờ đó đổi model chỉ cần thay VTON_PROVIDER trong .env mà không đụng pipeline hay Backend.
"""
from __future__ import annotations

import io
import json
import logging
import math
import os
import re
import threading
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import httpx
from PIL import Image, UnidentifiedImageError

from api.core.errors import ServiceError

LOGGER = logging.getLogger("yofaso.vton_provider")

FASHN_CATEGORY_MAP = {
    "upper_body": "tops",
    "lower_body": "bottoms",
    "dress": "one-pieces",
}


def resolve_fashn_category(vton_category: str) -> str:
    """Ánh xạ category catalog của YoFaSoShop sang enum của FASHN v1.6."""
    mapped = FASHN_CATEGORY_MAP.get(vton_category)
    if not mapped:
        raise ServiceError("GARMENT_CATEGORY_UNKNOWN", f"Category không hỗ trợ cho FASHN: {vton_category}")
    return mapped


def resolve_garment_photo_type(configured: str, *, has_cutout: bool) -> str:
    """Chọn garment_photo_type tối ưu: cutout sạch nền luôn dùng flat-lay khi cấu hình auto."""
    if configured in ("flat-lay", "model"):
        return configured
    return "flat-lay" if has_cutout else "auto"


def _load_fal_client(settings):
    """Kiểm tra FAL_KEY và import fal_client lười để API mock không phụ thuộc mạng."""
    if not settings.has_fal_key():
        raise ServiceError(
            "VTON_API_KEY_MISSING",
            "Chưa cấu hình FAL_KEY hợp lệ trong .env để chạy VTON.",
            status=503,
            retryable=False,
        )
    try:
        import fal_client
    except ImportError as exc:
        raise ServiceError(
            "MODEL_DEPENDENCY_MISSING",
            "Chưa cài fal-client; chạy pip install -r requirements-api.txt.",
            status=503,
            retryable=False,
        ) from exc
    os.environ["FAL_KEY"] = settings.fal_key_value()
    return fal_client


def _download_result_image(url: str, *, max_bytes: int, timeout: float = 60.0) -> Image.Image:
    """Tải ảnh kết quả từ CDN provider qua HTTPS có giới hạn dung lượng, trả về RGB sạch."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ServiceError("VTON_RESULT_INVALID", "URL ảnh kết quả từ provider không hợp lệ.", 502)

    chunks = bytearray()
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            with client.stream("GET", url) as response:
                if response.status_code != 200:
                    raise ServiceError(
                        "VTON_PROVIDER_UNAVAILABLE",
                        f"Không tải được ảnh kết quả VTON (HTTP {response.status_code}).",
                        status=503,
                        retryable=True,
                    )
                for chunk in response.iter_bytes():
                    if len(chunks) + len(chunk) > max_bytes:
                        raise ServiceError("VTON_RESULT_TOO_LARGE", "Ảnh kết quả VTON vượt dung lượng cho phép.", 502)
                    chunks.extend(chunk)
    except ServiceError:
        raise
    except httpx.HTTPError as exc:
        LOGGER.warning("Download VTON result failed: %s", exc)
        raise ServiceError("VTON_PROVIDER_UNAVAILABLE", "Lỗi mạng khi tải ảnh kết quả VTON.", 503, retryable=True) from exc

    try:
        with Image.open(io.BytesIO(chunks)) as img:
            rgb = img.convert("RGB")
            rgb.load()
            if min(rgb.size) < 64:
                raise ServiceError("VTON_RESULT_INVALID", "Ảnh kết quả VTON có kích thước bất thường.", 502)
            return rgb
    except ServiceError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ServiceError("VTON_RESULT_INVALID", "Dữ liệu ảnh trả về từ provider không hợp lệ.", 502) from exc


def _extract_image_url(result: dict | None) -> str:
    """Hỗ trợ cả output schema `images: [{url}]` (FASHN) lẫn `image: {url}`."""
    if not isinstance(result, dict):
        raise ServiceError("VTON_GENERATION_REJECTED", "Provider không trả về ảnh kết quả.", 502, retryable=True)
    images = result.get("images")
    if isinstance(images, list) and images and isinstance(images[0], dict) and images[0].get("url"):
        return str(images[0]["url"])
    image = result.get("image")
    if isinstance(image, dict) and image.get("url"):
        return str(image["url"])
    raise ServiceError(
        "VTON_GENERATION_REJECTED",
        "Không tạo được ảnh thử đồ (có thể bị từ chối kiểm duyệt nội dung); hãy thử ảnh khác.",
        status=422,
        retryable=False,
    )


def _translate_fal_error(exc: Exception, provider_name: str) -> ServiceError:
    """Đổi exception từ fal-client sang ServiceError an toàn, không lộ FAL_KEY."""
    text = str(exc).lower()
    LOGGER.warning("VTON provider %s failed: %s", provider_name, exc)
    if any(tok in text for tok in ("401", "403", "unauthorized", "invalid api key", "exhausted", "balance", "credit")):
        return ServiceError(
            "VTON_API_AUTH_FAILED",
            "FAL_KEY không hợp lệ hoặc tài khoản fal.ai hết credit.",
            status=503,
            retryable=False,
        )
    if any(tok in text for tok in ("moderation", "nsfw", "safety", "content policy", "explicit", "422")):
        return ServiceError(
            "VTON_GENERATION_REJECTED",
            "Ảnh không đạt kiểm duyệt hoặc không nhận diện được trang phục để thử đồ.",
            status=422,
            retryable=False,
        )
    return ServiceError(
        "VTON_PROVIDER_UNAVAILABLE",
        "Dịch vụ thử đồ AI tạm gián đoạn; vui lòng thử lại sau.",
        status=503,
        retryable=True,
    )


FASHN_EXPECTED_SECONDS = {
    "performance": 6.0,
    "balanced": 10.5,
    "quality": 16.0,
}


@contextmanager
def _cloud_render_ticker(
    report: Callable[[int, str, str], None],
    *,
    expected_seconds: float,
    stage: str,
    message: str,
    start_pct: int = 42,
    cap_pct: int = 80,
    interval_seconds: float = 0.8,
):
    """Báo tiến trình tiệm cận theo tốc độ thực của Genlook/FASHN; dừng sạch trước khi thoát."""
    stop = threading.Event()
    started_at = time.monotonic()
    tau = max(2.0, expected_seconds * 0.52)

    def _run() -> None:
        while not stop.wait(interval_seconds):
            elapsed = time.monotonic() - started_at
            frac = 1.0 - math.exp(-elapsed / tau)
            pct = min(cap_pct, start_pct + int((cap_pct - start_pct) * frac))
            report(pct, stage, message)

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=2.0)


def render_fashn_v16(
    person_path: Path,
    garment_path: Path,
    vton_category: str,
    metadata: dict,
    settings,
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> tuple[Image.Image, dict]:
    """Gọi fal-ai/fashn/tryon/v1.6 với tham số tối ưu cho shop thời trang."""
    fal_client = _load_fal_client(settings)
    category = resolve_fashn_category(vton_category)
    photo_type = resolve_garment_photo_type(
        settings.fashn_garment_photo_type,
        has_cutout=bool(metadata.get("has_cutout", False)),
    )

    progress_lock = threading.Lock()
    last_pct = 0

    def report(pct: int, stage: str, msg: str) -> None:
        nonlocal last_pct
        if not progress_cb:
            return
        with progress_lock:
            if pct < last_pct:
                return
            last_pct = pct
            progress_cb(pct, stage, msg)

    report(28, "UPLOADING", "Đang tải ảnh lên FASHN v1.6...")
    try:
        model_url = fal_client.upload_file(str(person_path))
        garment_url = fal_client.upload_file(str(garment_path))

        def on_queue_update(update) -> None:
            queued = getattr(fal_client, "Queued", None)
            in_progress = getattr(fal_client, "InProgress", None)
            if queued is not None and isinstance(update, queued):
                report(40, "VTON_RENDER", "Đang chờ slot xử lý trên FASHN v1.6...")
            elif in_progress is not None and isinstance(update, in_progress):
                report(44, "VTON_RENDER", "FASHN v1.6 đang ướm trang phục lên cơ thể...")

        segmentation_free = (
            bool(metadata["segmentation_free"])
            if "segmentation_free" in metadata and metadata["segmentation_free"] is not None
            else settings.fashn_segmentation_free
        )
        arguments = {
            "model_image": model_url,
            "garment_image": garment_url,
            "category": category,
            "mode": settings.fashn_mode,
            "garment_photo_type": photo_type,
            "moderation_level": settings.fashn_moderation_level,
            "num_samples": settings.fashn_num_samples,
            "segmentation_free": segmentation_free,
            "output_format": "png",
            "enable_safety_checker": True,
            "seed": int(metadata.get("seed", 42)),
        }
        report(38, "VTON_RENDER", "Đang kết nối FASHN v1.6...")
        expected = FASHN_EXPECTED_SECONDS.get(settings.fashn_mode, 14.0)
        with _cloud_render_ticker(
            report,
            expected_seconds=expected,
            stage="VTON_RENDER",
            message="FASHN v1.6 đang ướm trang phục lên cơ thể...",
            start_pct=44,
            cap_pct=80,
        ):
            result = fal_client.subscribe(
                settings.fashn_endpoint,
                arguments=arguments,
                with_logs=True,
                on_queue_update=on_queue_update,
            )
    except ServiceError:
        raise
    except Exception as exc:
        raise _translate_fal_error(exc, "fashn_v16") from exc

    image_url = _extract_image_url(result)
    report(84, "DOWNLOADING", "Đang tải ảnh kết quả chất lượng cao...")
    image = _download_result_image(
        image_url,
        max_bytes=settings.max_upload_bytes,
        timeout=float(settings.vton_download_timeout_seconds),
    )
    return image, {
        "provider": "fashn_v16",
        "endpoint": settings.fashn_endpoint,
        "category": category,
        "mode": settings.fashn_mode,
        "garmentPhotoType": photo_type,
        "segmentationFree": segmentation_free,
        "numSamples": settings.fashn_num_samples,
    }


_OUTERWEAR_SUBTYPES = {
    "short_sleeved_outwear",
    "long_sleeved_outwear",
    "short_sleeve_outwear",
    "long_sleeve_outwear",
    "short_sleeve_outerwear",
    "long_sleeve_outerwear",
}
_FAUX_LAYER_RE = re.compile(r"\b(gia\s+vest|gia\s+khoac|gia\s+gile|phoi\s+so\s+mi|2\s+trong\s+1|2-in-1)\b")
_GILE_RE = re.compile(r"\b(gile|ghile|ghi\s*le|gilet|waistcoat)\b")
_CARDIGAN_RE = re.compile(r"\bcardigan\b")
_BLAZER_RE = re.compile(r"\b(blazer|vest)\b")
_SLEEVELESS_RE = re.compile(r"\b(khong\s+tay|sat\s+nach|sleeveless)\b")
_JACKET_RE = re.compile(r"\b(ao\s+khoac|khoac\s+ngoai|jacket|coat|trench|mang\s+to|bomber|parka|windbreaker)\b")
_FLARED_TOP_RE = re.compile(
    r"\b(peplum|xoe|duoi\s+ca|babydoll|beo|tang|xep\s+ly|xep\s+nep|op\s+eo|nhun\s+eo|chiet\s+eo|ren|lace|flared|ruffle)\b"
)

_CATALOG_EN_MAP = {
    "OM_SAT": "slim fitted",
    "SUONG_VUA": "regular fit",
    "RONG_OVERSIZE": "relaxed oversized",
    "CAP_CAO": "high-waisted",
    "CAP_VUA": "mid-rise",
    "CAP_TRE": "low-rise",
    "KHONG_AP_DUNG": "",
    "AO_CROPTOP": "cropped length",
    "AO_TIEU_CHUAN": "standard length",
    "AO_DANG_DAI": "longline",
    "NGAN_TREN_GOI": "above-knee length",
    "LUNG_NGANG_GOI": "knee length",
    "MIDI_QUA_GOI": "midi length",
    "DAI_CHAM_GOT": "full length",
    "VAI_TRON": "solid plain",
    "HOA_TIET_NHO": "small pattern",
    "HOA_TIET_LON": "large pattern",
    "KE_SOC": "striped",
    "KE_CARO": "plaid/checkered",
    "IN_HINH": "printed",
    "short_sleeved_shirt": "short-sleeved top",
    "long_sleeved_shirt": "long-sleeved top",
    "short_sleeved_outwear": "short-sleeved outerwear",
    "long_sleeved_outwear": "long-sleeved outerwear",
    "vest": "sleeveless top",
    "sling": "camisole top",
    "shorts": "shorts",
    "trousers": "trousers",
    "skirt": "skirt",
    "short_sleeved_dress": "short-sleeved dress",
    "long_sleeved_dress": "long-sleeved dress",
    "vest_dress": "sleeveless dress",
    "sling_dress": "slip dress",
}

_OUTERWEAR_GENLOOK_GUIDANCE = {
    "gile": (
        "Sleeveless outerwear vest/gile worn layered OVER the person's existing inner top. "
        "Strictly preserve the exact neckline shape (round neck, V-neck, or lapel) and front closure state "
        "shown in the product image; do not invent a V-neck if photographed round-necked or closed. "
        "Keep the person's existing inner shirt and sleeves naturally visible through the armholes, "
        "along any natural neckline/collar opening, and at the hem; do not remove the inner top or "
        "turn the garment's inner back lining into an inner shirt"
    ),
    "blazer": (
        "Tailored outerwear blazer/suit jacket worn layered OVER the person's existing inner top. "
        "Strictly preserve the exact lapel, neckline opening, and button fastening shown in the product image; "
        "do not force or alter the neckline opening beyond the photo. "
        "Keep the person's existing inner shirt naturally visible only through the garment's actual "
        "front/neckline opening, cuffs, and hem; do not erase the inner top or mistake the blazer's "
        "inner back lining for an inner shirt"
    ),
    "cardigan": (
        "Outerwear knit cardigan worn layered OVER the person's existing inner top. "
        "Strictly preserve the exact neckline shape (V-neck, round neck, or collared) and button/front closure "
        "exactly as photographed; do not turn a closed or round neckline into a V-neck. "
        "Where the neckline or front placket naturally opens in the product photo, show the person's "
        "existing inner top underneath rather than bare skin or the cardigan's inner back panel"
    ),
    "jacket": (
        "Outerwear jacket/coat worn layered OVER the person's existing inner top. "
        "Strictly preserve the exact collar, neckline opening, and front closure state shown in the product image. "
        "Keep the person's existing inner top naturally visible only where the garment's actual openings, "
        "cuffs, or hem leave it exposed; do not erase the inner layer"
    ),
}


def _fold_ascii(text: object) -> str:
    """Chuyển tiếng Việt có dấu về chữ thường không dấu để nhận diện từ khóa outerwear ổn định."""
    if not text:
        return ""
    raw = str(text).strip().replace("đ", "d").replace("Đ", "d")
    normalized = unicodedata.normalize("NFD", raw)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn").lower()


def _translate_catalog_token(value: object) -> str:
    """Chuyển mã enum nội bộ tiếng Việt sang mô tả thời trang tiếng Anh sạch cho Genlook."""
    text = str(value or "").strip()
    if not text:
        return ""
    for candidate in (text, text.upper(), text.lower()):
        if candidate in _CATALOG_EN_MAP:
            return _CATALOG_EN_MAP[candidate]
    return text


def classify_outerwear_kind(vton_category: str, metadata: dict) -> str | None:
    """Phân loại áo khoác ngoài (gile/blazer/cardigan/jacket) để giữ lớp áo trong mà không nhận nhầm áo thun không tay hay áo giả vest."""
    if vton_category != "upper_body":
        return None
    folded_name = _fold_ascii(metadata.get("productName"))
    subtype = str(metadata.get("garmentSubtype") or "").strip().lower()
    if _FAUX_LAYER_RE.search(folded_name):
        return None
    if _GILE_RE.search(folded_name):
        return "gile"
    if _CARDIGAN_RE.search(folded_name):
        return "cardigan"
    if _BLAZER_RE.search(folded_name):
        if subtype == "vest" or _SLEEVELESS_RE.search(folded_name):
            return "gile"
        return "blazer"
    if _JACKET_RE.search(folded_name):
        return "jacket"
    if subtype in _OUTERWEAR_SUBTYPES:
        return "jacket"
    return None


_GENLOOK_MAX_UPLOAD_BYTES = 9_500_000  # Genlook giới hạn 10 MB/ảnh upload


def _prepare_genlook_upload(path: Path, filename_stem: str) -> tuple[str, bytes, str]:
    """Đọc ảnh local; tự nén JPEG chất lượng cao nếu ảnh > 9.5 MB để luôn vượt trần 10 MB của Genlook."""
    raw = path.read_bytes()
    if len(raw) <= _GENLOOK_MAX_UPLOAD_BYTES:
        if raw.startswith(b"\xff\xd8"):
            return f"{filename_stem}.jpg", raw, "image/jpeg"
        if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
            return f"{filename_stem}.webp", raw, "image/webp"
        return f"{filename_stem}.png", raw, "image/png"
    with Image.open(io.BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, "JPEG", quality=92, optimize=True)
        return f"{filename_stem}.jpg", buf.getvalue(), "image/jpeg"


def _build_genlook_product(
    vton_category: str,
    metadata: dict,
    *,
    has_reference_image: bool = False,
) -> tuple[str, str]:
    """Tạo title & description giàu ngữ nghĩa từ metadata catalog, khóa vùng giữ nguyên trang phục gốc."""
    outerwear_kind = classify_outerwear_kind(vton_category, metadata)
    region_label = {
        "upper_body": "Upper-body top",
        "lower_body": "Lower-body trousers or skirt",
        "dress": "Full-body dress / one-piece outfit",
    }.get(vton_category, "Garment")
    title = str(metadata.get("productName") or "").strip() or region_label
    folded_hint = f"{_fold_ascii(metadata.get('productName'))} {_fold_ascii(metadata.get('material'))}".strip()
    catalog_length = str(metadata.get("catalogLength") or "").strip().upper()

    if outerwear_kind:
        parts = [
            _OUTERWEAR_GENLOOK_GUIDANCE[outerwear_kind],
            (
                "Strictly preserve the person's existing lower-body garment (skirt, trousers, or shorts) "
                "completely unchanged in its exact original color, fabric, pleats, and length"
            ),
        ]
        fields = (
            ("Color", "colorName"),
            ("Material", "material"),
            ("Pattern", "pattern"),
            ("Fit", "catalogFit"),
            ("Length", "catalogLength"),
        )
    elif vton_category == "upper_body":
        parts = [
            region_label,
            (
                "Top ONLY (NOT a dress, NOT a full outfit). Replace ONLY the person's existing upper-body top. "
                "Strictly preserve the person's existing lower-body garment (skirt, trousers, or shorts) "
                "completely unchanged in its exact original color, hue, fabric, pleats, pattern, silhouette, and length; "
                "do NOT alter its tint or shape"
            ),
        ]
        if _FLARED_TOP_RE.search(folded_hint) or catalog_length == "AO_DANG_DAI":
            parts.append(
                "This is a separate top whose flared/peplum or longer hem ends naturally around hip level "
                "over the person's existing bottom; do NOT merge the hem into a dress and do NOT recolor or "
                "whiten the person's existing skirt or trousers"
            )
        elif catalog_length == "AO_CROPTOP":
            parts.append(
                "Cropped top ending at or above the natural waist; keep the person's existing bottom and waistband intact"
            )
        fields = (
            ("Subtype", "garmentSubtype"),
            ("Color", "colorName"),
            ("Material", "material"),
            ("Pattern", "pattern"),
            ("Fit", "catalogFit"),
            ("Length", "catalogLength"),
        )
    elif vton_category == "lower_body":
        parts = [
            region_label,
            (
                "Bottom ONLY (NOT a dress, NOT a full outfit). Replace ONLY the person's existing lower-body garment. "
                "Strictly preserve the person's existing upper-body shirt/top completely unchanged in its exact "
                "original color, hue, neckline, sleeves, silhouette, and fabric; do NOT alter its tint or shape"
            ),
        ]
        fields = (
            ("Subtype", "garmentSubtype"),
            ("Waist", "catalogWaist"),
            ("Color", "colorName"),
            ("Material", "material"),
            ("Pattern", "pattern"),
            ("Fit", "catalogFit"),
            ("Length", "catalogLength"),
        )
    else:
        parts = [
            region_label,
            (
                "Single one-piece dress/outfit replacing the existing outfit while matching the exact neckline, "
                "sleeves, waistline, silhouette, length, and color photographed"
            ),
        ]
        fields = (
            ("Subtype", "garmentSubtype"),
            ("Waist", "catalogWaist"),
            ("Color", "colorName"),
            ("Material", "material"),
            ("Pattern", "pattern"),
            ("Fit", "catalogFit"),
            ("Length", "catalogLength"),
        )

    for label, key in fields:
        val = _translate_catalog_token(metadata.get(key))
        if val:
            parts.append(f"{label}: {val}")

    if has_reference_image:
        parts.append(
            "Image 1 is the ONLY source of exact garment color, pattern, and fabric texture; "
            "Image 2 is a cropped silhouette/drape reference ONLY showing how this garment fits and where its hem ends "
            "(always strictly follow Image 1's color even if Image 2 is a different colorway)"
        )
    return title, ". ".join(parts) + "."


def _translate_genlook_error(status_code: int, payload: dict | str | None) -> ServiceError:
    """Chuyển mã lỗi HTTP/JSON của Genlook sang ServiceError chuẩn, không lộ GENLOOK_API_KEY."""
    code = str(payload.get("code") or payload.get("errorCode") or "").upper() if isinstance(payload, dict) else ""
    msg = str(payload.get("message") or "")[:200] if isinstance(payload, dict) else ""
    details = payload.get("details") if isinstance(payload, dict) else None
    LOGGER.warning(
        "VTON provider genlook failed: status=%s code=%s message=%s details=%s",
        status_code,
        code,
        msg,
        details,
    )
    if status_code in (401, 403) or code in {"UNAUTHORIZED", "INVALID_API_KEY", "MISSING_API_KEY"}:
        return ServiceError(
            "VTON_API_AUTH_FAILED",
            "GENLOOK_API_KEY không hợp lệ hoặc đã bị thu hồi.",
            status=503,
            retryable=False,
        )
    if status_code == 402 or code == "INSUFFICIENT_CREDITS":
        return ServiceError(
            "VTON_API_AUTH_FAILED",
            "Tài khoản Genlook đã hết credit; vui lòng nạp thêm trên platform.genlook.app.",
            status=503,
            retryable=False,
        )
    if code == "VALIDATION_FAILED":
        return ServiceError(
            "VTON_REQUEST_INVALID",
            "Payload gửi tới Genlook không hợp lệ; kiểm tra log worker để xem trường bị từ chối.",
            status=502,
            retryable=False,
        )
    if status_code == 400 or code in {
        "NO_PERSON_DETECTED", "PERSON_IMAGE_TOO_SMALL", "PERSON_IMAGE_BLANK", "PERSON_TOO_FAR",
        "PRODUCT_IMAGE_TOO_SMALL", "CONTENT_POLICY_VIOLATION",
        "UNSUPPORTED_IMAGE_TYPE", "PRODUCT_IMAGES_REQUIRED", "CUSTOMER_IMAGE_REQUIRED",
        "INVALID_IMAGE_INPUT", "INVALID_IMAGE",
    }:
        return ServiceError(
            "VTON_GENERATION_REJECTED",
            "Genlook từ chối ảnh đầu vào (không nhận diện được người hoặc định dạng ảnh chưa phù hợp).",
            status=422,
            retryable=False,
        )
    return ServiceError(
        "VTON_PROVIDER_UNAVAILABLE",
        "Dịch vụ Genlook tạm gián đoạn hoặc quá hạn; vui lòng thử lại sau.",
        status=503,
        retryable=True,
    )


def _safe_json(response: httpx.Response) -> dict | str:
    try:
        data = response.json()
        return data if isinstance(data, dict) else str(data)
    except Exception:
        return response.text[:300]


def render_genlook(
    person_path: Path,
    garment_path: Path,
    vton_category: str,
    metadata: dict,
    settings,
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> tuple[Image.Image, dict]:
    """Gọi Genlook Try-On API: upload ảnh khách với crop=false (giữ khung gốc) + multipart cutout sản phẩm."""
    if not settings.has_genlook_key():
        raise ServiceError(
            "VTON_API_KEY_MISSING",
            "Chưa cấu hình GENLOOK_API_KEY hợp lệ trong .env để chạy Genlook.",
            status=503,
            retryable=False,
        )

    api_key = settings.genlook_key_value()
    base = settings.genlook_base_url.rstrip("/")
    parsed_base = urlparse(base)
    if parsed_base.scheme != "https" or not parsed_base.netloc:
        raise ServiceError("VTON_PROVIDER_INVALID", "GENLOOK_BASE_URL phải dùng HTTPS hợp lệ.", 500)

    progress_lock = threading.Lock()
    last_pct = 0

    def report(pct: int, stage: str, msg: str) -> None:
        nonlocal last_pct
        if not progress_cb:
            return
        with progress_lock:
            if pct < last_pct:
                return
            last_pct = pct
            progress_cb(pct, stage, msg)

    headers = {"x-api-key": api_key}
    person_file = _prepare_genlook_upload(person_path, "person")
    garment_file = _prepare_genlook_upload(garment_path, "product")
    raw_ref_path = metadata.get("referencePath")
    ref_path = Path(raw_ref_path) if raw_ref_path else None
    has_ref = bool(ref_path and ref_path.is_file())
    product_images = [{"source": {"fileKey": "product"}}]
    upload_files = {"product": garment_file}
    if has_ref and ref_path is not None:
        product_images.append({"source": {"fileKey": "product_ref"}})
        upload_files["product_ref"] = _prepare_genlook_upload(ref_path, "product_ref")
    outerwear_kind = classify_outerwear_kind(vton_category, metadata)
    raw_inner_path = metadata.get("innerTopPath") if outerwear_kind else None
    inner_path = Path(raw_inner_path) if raw_inner_path else None
    has_inner_top = bool(inner_path and inner_path.is_file())
    raw_preserved_path = (
        metadata.get("preservedGarmentPath")
        if (not has_inner_top and vton_category in ("upper_body", "lower_body"))
        else None
    )
    preserved_path = Path(raw_preserved_path) if raw_preserved_path else None
    has_preserved_layer = bool(preserved_path and preserved_path.is_file())
    title, description = _build_genlook_product(vton_category, metadata, has_reference_image=has_ref)
    outer_product = {
        "title": title,
        "description": description,
        "images": product_images,
    }
    products_payload = [outer_product]
    sync_files = dict(upload_files)
    used_inner_top = False
    used_preserved_layer = False
    if has_inner_top and inner_path is not None:
        inner_desc = (
            "Base-layer inner shirt/top currently worn by the person underneath outerwear. "
            "Keep this exact inner top on the person underneath the outer layer, preserving its exact color, "
            "neckline, sleeves, and fabric visible through any lapels, V-neck opening, armholes, cuffs, or hem. "
            "Match the exact original color, hue, and shade shown in the cutout image without shifting tone."
        )
        inner_product = {
            "title": "Existing inner base layer top",
            "description": inner_desc,
            "images": [{"source": {"fileKey": "inner_top"}}],
        }
        products_payload = [inner_product, outer_product]
        sync_files = {"inner_top": _prepare_genlook_upload(inner_path, "inner_top"), **upload_files}
        used_inner_top = True
    elif has_preserved_layer and preserved_path is not None:
        preserved_label = _translate_catalog_token(metadata.get("preservedGarmentLabel"))
        if vton_category == "upper_body":
            p_title = f"Existing lower-body {preserved_label or 'skirt or trousers'}"
            p_desc = (
                "Customer's existing lower-body garment worn as a separate bottom piece paired with the new top. "
                "Strictly preserve its exact original color, pleats, fabric, silhouette, and length completely unchanged; "
                "do NOT recolor it white, turn a skirt into shorts or trousers, or merge it with the top into a dress. "
                "Match the exact original color, hue, and shade shown in the cutout image without shifting tone."
            )
        else:
            p_title = f"Existing upper-body {preserved_label or 'top'}"
            p_desc = (
                "Customer's existing upper-body shirt/top kept completely unchanged in its exact original color, "
                "neckline, sleeves, and fabric paired with the new bottom. "
                "Match the exact original color, hue, and shade shown in the cutout image without shifting tone."
            )
        preserved_product = {
            "title": p_title,
            "description": p_desc,
            "images": [{"source": {"fileKey": "preserved_garment"}}],
        }
        # Đặt món giữ nguyên ở vị trí 0, món thử mới ở vị trí 1 để gấu áo peplum/cạp cao phủ tự nhiên bên ngoài
        products_payload = [preserved_product, outer_product]
        sync_files = {"preserved_garment": _prepare_genlook_upload(preserved_path, "preserved_garment"), **upload_files}
        used_preserved_layer = True
    timeout_s = float(settings.genlook_timeout_seconds)

    try:
        with httpx.Client(timeout=timeout_s, follow_redirects=False) as client:
            # Bước 1: Upload ảnh khách qua /images/upload để điều khiển crop=false (không bị cắt 4:5!)
            report(30, "UPLOADING", "Đang tải ảnh khách lên Genlook (giữ nguyên khung gốc)...")
            up_resp = client.post(
                f"{base}/images/upload",
                headers=headers,
                files={"file": person_file},
                data={
                    "crop": "true" if settings.genlook_crop else "false",
                    "keepForDays": str(settings.genlook_keep_for_days),
                },
            )
            up_body = _safe_json(up_resp)
            if up_resp.status_code >= 400 or not isinstance(up_body, dict) or not up_body.get("imageId"):
                raise _translate_genlook_error(up_resp.status_code, up_body)
            image_id = str(up_body["imageId"])

            # Bước 2: Gọi /try-on/sync dạng multipart (gửi bytes cutout qua fileKey, không cần public URL)
            report(42, "VTON_RENDER", "Genlook đang mặc trang phục lên ảnh...")
            request_body = {
                "products": products_payload,
                "person": {
                    "image": {"source": {"id": image_id}},
                    "keepHeadCovering": True,
                },
                "output": {
                    "resolution": settings.genlook_resolution,
                    "watermark": settings.genlook_watermark,
                    "aiLabel": settings.genlook_ai_label,
                },
            }
            tryon_headers = dict(headers)
            if metadata.get("sessionId"):
                tryon_headers["Idempotency-Key"] = str(metadata["sessionId"])[:255]

            with _cloud_render_ticker(
                report,
                expected_seconds=12.0,
                stage="VTON_RENDER",
                message="Genlook đang mặc trang phục lên ảnh...",
            ):
                sync_resp = client.post(
                    f"{base}/try-on/sync",
                    headers=tryon_headers,
                    data={"data": json.dumps(request_body, ensure_ascii=False)},
                    files=sync_files,
                )
            sync_body = _safe_json(sync_resp)
            # Nếu Genlook từ chối payload 2-product (400 / VALIDATION_FAILED), tự fallback 1 lần về 1-product
            if (used_inner_top or used_preserved_layer) and (
                sync_resp.status_code == 400
                or (isinstance(sync_body, dict) and str(sync_body.get("code") or "").upper() == "VALIDATION_FAILED")
            ):
                LOGGER.warning(
                    "Genlook 2-product layering rejected (status=%s inner=%s preserved=%s); retrying single-product.",
                    sync_resp.status_code,
                    used_inner_top,
                    used_preserved_layer,
                )
                used_inner_top = False
                used_preserved_layer = False
                request_body["products"] = [outer_product]
                fallback_headers = dict(headers)
                if metadata.get("sessionId"):
                    fallback_headers["Idempotency-Key"] = f"{str(metadata['sessionId'])[:248]}-single"
                sync_resp = client.post(
                    f"{base}/try-on/sync",
                    headers=fallback_headers,
                    data={"data": json.dumps(request_body, ensure_ascii=False)},
                    files=upload_files,
                )
                sync_body = _safe_json(sync_resp)
            if sync_resp.status_code >= 400 or not isinstance(sync_body, dict):
                raise _translate_genlook_error(sync_resp.status_code, sync_body)

            data = sync_body
            # Bước 3: Nếu trả 202 (chạy quá 90s) thì poll /generations/{generationId}
            if sync_resp.status_code == 202 or data.get("status") in {"PENDING", "PROCESSING"}:
                gen_id = str(data.get("generationId") or "")
                if not gen_id:
                    raise _translate_genlook_error(502, data)
                deadline = time.monotonic() + max(30.0, timeout_s)
                while time.monotonic() < deadline:
                    report(68, "VTON_RENDER", "Đang chờ Genlook hoàn tất xử lý ảnh...")
                    time.sleep(2.0)
                    poll_resp = client.get(f"{base}/generations/{gen_id}", headers=headers)
                    poll_body = _safe_json(poll_resp)
                    if poll_resp.status_code >= 400 or not isinstance(poll_body, dict):
                        raise _translate_genlook_error(poll_resp.status_code, poll_body)
                    status = str(poll_body.get("status") or "").upper()
                    if status == "COMPLETED":
                        data = poll_body
                        break
                    if status == "FAILED":
                        raise _translate_genlook_error(502, poll_body)
                else:
                    raise ServiceError("VTON_PROVIDER_UNAVAILABLE", "Genlook xử lý quá thời gian chờ.", 503, retryable=True)
    except ServiceError:
        raise
    except httpx.HTTPError as exc:
        LOGGER.warning("VTON provider genlook network error: %s", exc)
        raise ServiceError("VTON_PROVIDER_UNAVAILABLE", "Lỗi kết nối mạng tới Genlook; vui lòng thử lại.", 503, retryable=True) from exc

    result_url = data.get("resultImageUrl")
    if not result_url:
        raise ServiceError("VTON_GENERATION_REJECTED", "Genlook không trả về resultImageUrl.", 502, retryable=True)

    report(82, "DOWNLOADING", "Đang tải ảnh kết quả chất lượng cao từ Genlook...")
    image = _download_result_image(
        str(result_url),
        max_bytes=settings.max_upload_bytes,
        timeout=float(settings.vton_download_timeout_seconds),
    )
    provider_meta = {
        "provider": "genlook",
        "endpoint": f"{base}/try-on/sync",
        "generationId": data.get("generationId"),
        "category": vton_category,
        "layerMode": "outerwear" if outerwear_kind else "replace",
        "crop": settings.genlook_crop,
        "resolution": settings.genlook_resolution,
        "usedReferenceImage": has_ref,
        "usedInnerTopLayer": used_inner_top,
        "usedPreservedGarmentLayer": used_preserved_layer,
    }
    if outerwear_kind:
        provider_meta["outerwearKind"] = outerwear_kind
    return image, provider_meta


PROVIDERS = {
    "genlook": render_genlook,
    "fashn_v16": render_fashn_v16,
}


def render_vton(
    person_path: Path,
    garment_path: Path,
    vton_category: str,
    metadata: dict,
    settings,
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> tuple[Image.Image, dict]:
    """Điều phối tới provider đang chọn trong .env (VTON_PROVIDER)."""
    provider_name = settings.vton_provider
    fn = PROVIDERS.get(provider_name)
    if fn is None:
        raise ServiceError("VTON_PROVIDER_INVALID", f"Provider VTON không được hỗ trợ: {provider_name}", 500)
    return fn(person_path, garment_path, vton_category, metadata, settings, progress_cb=progress_cb)

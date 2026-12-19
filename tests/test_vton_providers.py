"""Kiểm thử Cloud VTON Provider Adapters (Genlook chính & FASHN v1.6 dự phòng) không gọi mạng thật."""
import io
import sys
import time
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr

from api.application import create_app
from api.core.errors import ServiceError
from api.core.store import Store
from api.services.pipeline import Pipeline, prepare_garment_canvas
from api.services.vton_providers import (
    _build_genlook_product,
    _download_result_image,
    classify_outerwear_kind,
    render_vton,
    resolve_fashn_category,
    resolve_garment_photo_type,
)


def _png_bytes(size=(256, 384), color=(180, 210, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


class _FakeFalClient:
    """Stub fal_client ghi lại tham số subscribe để verify contract không tốn credit."""

    class InProgress:
        def __init__(self, logs=None):
            self.logs = logs or []

    def __init__(self, response=None, error=None):
        self.uploaded = []
        self.calls = []
        self.response = response or {"images": [{"url": "https://cdn.fashn.ai/fake/output_0.png"}]}
        self.error = error

    def upload_file(self, path: str) -> str:
        self.uploaded.append(path)
        return f"https://fal.media/files/upload_{len(self.uploaded)}.png"

    def subscribe(self, endpoint: str, *, arguments: dict, with_logs: bool = False, on_queue_update=None):
        self.calls.append((endpoint, arguments))
        if on_queue_update:
            on_queue_update(self.InProgress([{"message": "rendering"}]))
        if self.error:
            raise self.error
        return self.response


def test_fashn_category_and_photo_type_mapping():
    assert resolve_fashn_category("upper_body") == "tops"
    assert resolve_fashn_category("lower_body") == "bottoms"
    assert resolve_fashn_category("dress") == "one-pieces"
    with pytest.raises(ServiceError) as exc:
        resolve_fashn_category("unknown")
    assert exc.value.code == "GARMENT_CATEGORY_UNKNOWN"

    # auto + cutout -> flat-lay; auto + raw -> auto; explicit override giữ nguyên
    assert resolve_garment_photo_type("auto", has_cutout=True) == "flat-lay"
    assert resolve_garment_photo_type("auto", has_cutout=False) == "auto"
    assert resolve_garment_photo_type("flat-lay", has_cutout=False) == "flat-lay"
    assert resolve_garment_photo_type("model", has_cutout=True) == "model"


def test_prepare_garment_canvas_handles_cutout_and_raw_images():
    cutout = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    for y in range(4, 96):
        for x in range(4, 96):
            cutout.putpixel((x, y), (242, 220, 225, 255))
    rgb, bg, mask = prepare_garment_canvas(cutout)
    assert bg == (255, 255, 255)
    assert rgb.getpixel((0, 0)) == (255, 255, 255)
    assert mask is not None and mask.shape == (rgb.height, rgb.width)
    ys, _ = np.where(mask)
    assert (ys.max() - ys.min()) / rgb.height <= 0.78

    raw = Image.new("RGB", (200, 300), (200, 180, 170))
    rgb_raw, _, mask_raw = prepare_garment_canvas(raw)
    assert rgb_raw.size == (200, 300)
    assert mask_raw is None


def test_render_fashn_locks_num_samples_and_passes_expected_schema(settings, tmp_path, monkeypatch):
    settings.vton_provider = "fashn_v16"
    settings.fal_key = "real-fal-test-key"
    fake_fal = _FakeFalClient()
    monkeypatch.setitem(sys.modules, "fal_client", fake_fal)

    person_p = tmp_path / "person.png"
    garment_p = tmp_path / "garment.png"
    Image.new("RGB", (256, 384), "white").save(person_p)
    Image.new("RGB", (256, 384), "pink").save(garment_p)

    stages = []
    with patch("api.services.vton_providers._download_result_image", return_value=Image.new("RGB", (864, 1296), "pink")):
        img, meta = render_vton(
            person_p,
            garment_p,
            "dress",
            {"has_cutout": True, "seed": 77, "samples": 4},  # legacy samples=4 không được nhân phí FASHN!
            settings,
            progress_cb=lambda pct, st, msg: stages.append((pct, st)),
        )

    assert img.size == (864, 1296)
    assert meta["provider"] == "fashn_v16"
    assert meta["category"] == "one-pieces"
    assert meta["garmentPhotoType"] == "flat-lay"
    assert meta["numSamples"] == 1
    assert len(fake_fal.calls) == 1
    endpoint, args = fake_fal.calls[0]
    assert endpoint == "fal-ai/fashn/tryon/v1.6"
    assert args["category"] == "one-pieces"
    assert args["mode"] == "quality"
    assert args["garment_photo_type"] == "flat-lay"
    assert args["num_samples"] == 1
    assert args["segmentation_free"] is True
    assert args["seed"] == 77
    assert any(stage == "VTON_RENDER" for _, stage in stages)


def test_default_provider_is_genlook_and_kling_o1_is_rejected(settings, tmp_path):
    """Genlook là provider mặc định; kling_o1 đã bị loại bỏ hoàn toàn."""
    from pydantic import ValidationError
    from api.core.config import Settings

    assert settings.vton_provider == "genlook"
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            ai_internal_api_key="x" * 40,
            vton_provider="kling_o1",
        )
    person_p = tmp_path / "person.png"
    garment_p = tmp_path / "garment.png"
    Image.new("RGB", (256, 384), "white").save(person_p)
    Image.new("RGB", (256, 384), "blue").save(garment_p)
    object.__setattr__(settings, "vton_provider", "kling_o1")
    with pytest.raises(ServiceError) as exc:
        render_vton(person_p, garment_p, "upper_body", {}, settings)
    assert exc.value.code == "VTON_PROVIDER_INVALID"


def test_provider_errors_and_download_ssrf_guard(settings, tmp_path, monkeypatch):
    settings.vton_provider = "fashn_v16"
    person_p = tmp_path / "person.png"
    garment_p = tmp_path / "garment.png"
    Image.new("RGB", (256, 384), "white").save(person_p)
    Image.new("RGB", (256, 384), "white").save(garment_p)

    # 1. Thiếu FAL_KEY -> 503 non-retryable
    settings.fal_key = None
    with pytest.raises(ServiceError) as exc:
        render_vton(person_p, garment_p, "upper_body", {}, settings)
    assert exc.value.code == "VTON_API_KEY_MISSING" and not exc.value.retryable

    # 2. Placeholder CHANGE_ME -> cũng bị chặn
    settings.fal_key = "CHANGE_ME_FAL_API_KEY"
    assert settings.has_fal_key() is False

    # 3. Auth error -> VTON_API_AUTH_FAILED không lộ key
    settings.fal_key = "secret-key-never-leak"
    monkeypatch.setitem(sys.modules, "fal_client", _FakeFalClient(error=RuntimeError("401 Unauthorized secret-key-never-leak")))
    with pytest.raises(ServiceError) as auth_exc:
        render_vton(person_p, garment_p, "upper_body", {}, settings)
    assert auth_exc.value.code == "VTON_API_AUTH_FAILED"
    assert "secret-key-never-leak" not in auth_exc.value.message

    # 4. Moderation / safety refusal -> 422 non-retryable
    monkeypatch.setitem(sys.modules, "fal_client", _FakeFalClient(error=RuntimeError("Blocked by content moderation policy")))
    with pytest.raises(ServiceError) as mod_exc:
        render_vton(person_p, garment_p, "upper_body", {}, settings)
    assert mod_exc.value.code == "VTON_GENERATION_REJECTED" and not mod_exc.value.retryable

    # 5. Non-HTTPS URL bị từ chối ở lớp download
    with pytest.raises(ServiceError) as url_exc:
        _download_result_image("http://127.0.0.1/internal.png", max_bytes=10_000_000)
    assert url_exc.value.code == "VTON_RESULT_INVALID"


def test_pipeline_real_tryon_uses_fashn_and_sets_evaluated_quality(settings, monkeypatch):
    """End-to-end Pipeline.tryon() chế độ real: YOLO validation -> FASHN -> lưu asset PNG, không gọi OOTD."""
    settings.ai_mode = "real"
    settings.vton_provider = "fashn_v16"
    settings.fal_key = "real-fal-test-key"
    pipeline = Pipeline(settings)

    person_asset = pipeline.assets.upload(_png_bytes((300, 500), (230, 210, 200)), "person")
    # Cutout garment với alpha trong suốt
    cutout = Image.new("RGBA", (256, 384), (0, 0, 0, 0))
    for y in range(40, 340):
        for x in range(40, 216):
            cutout.putpixel((x, y), (245, 195, 205, 255))
    buf = io.BytesIO()
    cutout.save(buf, "PNG")
    garment_asset = pipeline.assets.upload(buf.getvalue(), "garment")

    # Mock YOLO pose validation thành công -> full_body
    monkeypatch.setattr(
        pipeline.vision,
        "validate_person",
        lambda img: {"accepted": True, "personFrame": "full_body", "simulated": False, "warnings": []},
    )

    fake_fal = _FakeFalClient()
    monkeypatch.setitem(sys.modules, "fal_client", fake_fal)

    payload = {
        "sessionId": "TD_FASHN_01",
        "productId": "SP001",
        "variantId": "BT001",
        "personAssetId": person_asset["assetId"],
        "garmentAssetId": garment_asset["assetId"],
        "vtonCategory": "dress",
        "garmentSubtype": "long_sleeved_dress",
        "garmentLength": "LONG",
        "seed": 42,
        "samples": 4,
    }
    job = pipeline.store.submit(
        "TRY_ON",
        "TD_FASHN_01",
        payload,
        [person_asset["assetId"], garment_asset["assetId"]],
        "real",
        20,
    )

    with patch("api.services.vton_providers._download_result_image", return_value=Image.new("RGB", (864, 1296), (245, 195, 205))):
        result = pipeline.run(job)

    assert result["simulated"] is False
    assert result["quality"]["evaluated"] is True
    assert result["quality"]["provider"] == "fashn_v16"
    assert result["provider"]["category"] == "one-pieces"
    assert result["provider"]["garmentPhotoType"] == "flat-lay"
    assert result["route"]["personFrame"] == "full_body"
    assert result["resultAsset"]["width"] == 864
    assert result["resultAsset"]["height"] == 1296
    # Thư mục tạm jobs/{job_id} đã được dọn sạch sau khi lưu asset
    assert not (settings.runtime_dir / "jobs" / job["id"]).exists()


def test_real_health_ready_does_not_require_ootdiffusion(settings, tmp_path):
    """Chế độ real chỉ cần DeepFashion2 + YOLO Pose + FAL_KEY + heartbeat (không cần OOTD)."""
    settings.ai_mode = "real"
    settings.vton_provider = "fashn_v16"
    df = tmp_path / "deepfashion.pt"
    pose = tmp_path / "pose.pt"
    df.write_bytes(b"ok")
    pose.write_bytes(b"ok")
    settings.deepfashion_weights = df
    settings.pose_weights = pose
    Store(settings).heartbeat(time.time(), "real", write=True)

    # Thiếu FAL_KEY -> 503
    settings.fal_key = None
    with TestClient(create_app(settings)) as c:
        c.headers["X-Internal-API-Key"] = settings.ai_internal_api_key.get_secret_value()
        assert c.get("/health/ready").status_code == 503

    # Có FAL_KEY -> 200 ready mà không hề có OOTDiffusion, và không bao giờ lộ key
    settings.fal_key = SecretStr("fal-secret-do-not-expose")
    with TestClient(create_app(settings)) as c:
        c.headers["X-Internal-API-Key"] = settings.ai_internal_api_key.get_secret_value()
        ready = c.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["vtonProvider"] == "fashn_v16"
        models = c.get("/internal/v1/models")
        assert models.status_code == 200
        assert "fal-secret-do-not-expose" not in models.text
        assert all("OOTDiffusion" not in m["name"] for m in models.json()["models"])
        assert all("Qwen" not in m["name"] and "VLM" not in m["name"] for m in models.json()["models"])
        assert any(m["name"] == "SAM 2.1 Large" for m in models.json()["models"])
        cfg = c.get("/internal/v1/config-check")
        assert cfg.status_code == 200 and cfg.json()["vtonReady"] is True
        assert "fal-secret-do-not-expose" not in cfg.text


def test_switch_provider_to_genlook_keeps_crop_off_and_uploads_local_cutout(settings, tmp_path):
    """VTON_PROVIDER=genlook upload ảnh khách với crop=false, gửi cutout multipart, không cần public URL."""
    import json

    import httpx

    settings.vton_provider = "genlook"
    settings.genlook_api_key = SecretStr("gk_test_secret_never_leak")
    settings.genlook_crop = False

    person_p = tmp_path / "person.png"
    garment_p = tmp_path / "garment.png"
    Image.new("RGB", (300, 500), "white").save(person_p)
    Image.new("RGB", (256, 384), "beige").save(garment_p)

    captured = []

    class _FakeResponse:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    class _FakeHttpxClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, *, headers=None, files=None, data=None):
            captured.append(("POST", url, headers, list((files or {}).keys()), data))
            if url.endswith("/images/upload"):
                return _FakeResponse(200, {"imageId": "ephemeral/customer/ttl-1d/test-id.png"})
            return _FakeResponse(
                200,
                {
                    "generationId": "gen_sync_001",
                    "status": "COMPLETED",
                    "resultImageUrl": "https://storage.googleapis.com/genlook/out.png",
                },
            )

        def get(self, url, *, headers=None):
            captured.append(("GET", url, headers, [], None))
            return _FakeResponse(200, {"status": "COMPLETED", "resultImageUrl": "https://storage.googleapis.com/genlook/out.png"})

    with (
        patch.object(httpx, "Client", _FakeHttpxClient),
        patch("api.services.vton_providers._download_result_image", return_value=Image.new("RGB", (900, 1200), "beige")),
    ):
        img, meta = render_vton(
            person_p,
            garment_p,
            "dress",
            {
                "sessionId": "TD_GENLOOK_01",
                "productName": "Đầm sơ mi xếp tầng kem",
                "colorName": "Kem",
                "material": "Cotton",
                "catalogFit": "SUONG_VUA",
            },
            settings,
        )

    assert img.size == (900, 1200)
    assert meta["provider"] == "genlook"
    assert meta["crop"] is False
    assert meta["generationId"] == "gen_sync_001"
    assert len(captured) == 2

    # Verify bước 1: upload customer photo với crop="false" (bắt buộc để giữ khung ảnh gốc!)
    _, up_url, up_headers, up_files, up_data = captured[0]
    assert up_url == "https://api.genlook.app/tryon/v1/images/upload"
    assert up_headers["x-api-key"] == "gk_test_secret_never_leak"
    assert up_files == ["file"]
    assert up_data["crop"] == "false"

    # Verify bước 2: /try-on/sync multipart với person.source.id + product fileKey + Idempotency-Key
    _, sync_url, sync_headers, sync_files, sync_data = captured[1]
    assert sync_url == "https://api.genlook.app/tryon/v1/try-on/sync"
    assert sync_headers["Idempotency-Key"] == "TD_GENLOOK_01"
    assert sync_files == ["product"]
    body = json.loads(sync_data["data"])
    assert "keepHeadCovering" not in body
    assert body["person"] == {
        "image": {"source": {"id": "ephemeral/customer/ttl-1d/test-id.png"}},
        "keepHeadCovering": True,
    }
    assert body["products"][0]["images"] == [{"source": {"fileKey": "product"}}]
    assert body["products"][0]["title"] == "Đầm sơ mi xếp tầng kem"
    assert body["output"] == {"resolution": "default", "watermark": False, "aiLabel": False}


def test_genlook_202_polling_errors_and_health_ready(settings, tmp_path):
    """Kiểm tra nhánh 202 polling, ánh xạ lỗi 402/400 và /health/ready khi chọn VTON_PROVIDER=genlook."""
    import json

    import httpx

    settings.vton_provider = "genlook"
    settings.fal_key = None  # Không cần FAL_KEY khi dùng genlook!
    person_p = tmp_path / "person.png"
    garment_p = tmp_path / "garment.png"
    Image.new("RGB", (256, 384), "white").save(person_p)
    Image.new("RGB", (256, 384), "blue").save(garment_p)

    # 1. Thiếu GENLOOK_API_KEY -> VTON_API_KEY_MISSING
    settings.genlook_api_key = None
    with pytest.raises(ServiceError) as missing_exc:
        render_vton(person_p, garment_p, "upper_body", {}, settings)
    assert missing_exc.value.code == "VTON_API_KEY_MISSING"

    # 2. 202 -> poll /generations/{id} -> COMPLETED
    settings.genlook_api_key = SecretStr("gk_poll_secret")
    poll_calls = []

    class _FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    class _PollingClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            if url.endswith("/images/upload"):
                return _FakeResp(200, {"imageId": "ephemeral/img-202"})
            return _FakeResp(202, {"generationId": "gen_202", "status": "PROCESSING"})

        def get(self, url, **kwargs):
            poll_calls.append(url)
            if len(poll_calls) == 1:
                return _FakeResp(200, {"generationId": "gen_202", "status": "PROCESSING"})
            return _FakeResp(
                200,
                {"generationId": "gen_202", "status": "COMPLETED", "resultImageUrl": "https://storage.googleapis.com/g/ok.png"},
            )

    with (
        patch.object(httpx, "Client", _PollingClient),
        patch("api.services.vton_providers.time.sleep", lambda _: None),
        patch("api.services.vton_providers._download_result_image", return_value=Image.new("RGB", (800, 1200), "blue")),
    ):
        img, meta = render_vton(person_p, garment_p, "upper_body", {}, settings)
    assert img.size == (800, 1200) and meta["generationId"] == "gen_202"
    assert len(poll_calls) == 2 and poll_calls[0].endswith("/generations/gen_202")

    # 3. 402 INSUFFICIENT_CREDITS -> VTON_API_AUTH_FAILED không lộ key
    class _ErrorClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            if url.endswith("/images/upload"):
                return _FakeResp(200, {"imageId": "ephemeral/img-err"})
            return _FakeResp(402, {"code": "INSUFFICIENT_CREDITS", "message": "Top up gk_poll_secret"})

    with patch.object(httpx, "Client", _ErrorClient):
        with pytest.raises(ServiceError) as credit_exc:
            render_vton(person_p, garment_p, "upper_body", {}, settings)
    assert credit_exc.value.code == "VTON_API_AUTH_FAILED"
    assert "gk_poll_secret" not in credit_exc.value.message

    # 4. /health/ready chế độ real với genlook chỉ cần GENLOOK_API_KEY (không cần FAL_KEY)
    settings.ai_mode = "real"
    df = tmp_path / "df.pt"
    pose = tmp_path / "pose.pt"
    df.write_bytes(b"ok")
    pose.write_bytes(b"ok")
    settings.deepfashion_weights = df
    settings.pose_weights = pose
    Store(settings).heartbeat(time.time(), "real", write=True)
    with TestClient(create_app(settings)) as c:
        c.headers["X-Internal-API-Key"] = settings.ai_internal_api_key.get_secret_value()
        ready = c.get("/health/ready")
        assert ready.status_code == 200 and ready.json()["vtonProvider"] == "genlook"
        cfg = c.get("/internal/v1/config-check")
        assert cfg.status_code == 200 and cfg.json()["vtonReady"] is True and cfg.json()["genlookCrop"] is False
        assert cfg.json()["genlookUseReferenceImage"] is True
        assert cfg.json()["genlookOuterwearLayerEnabled"] is False
        assert cfg.json()["genlookPreserveBottomLayerEnabled"] is False
        assert cfg.json()["genlookBleedGuardEnabled"] is True
        assert cfg.json()["bleedGuardVersion"] == 5
        assert cfg.json()["fashnFallbackReady"] is False
        assert "gk_poll_secret" not in cfg.text



def test_resolve_vision_device_falls_back_to_cpu_when_cuda_unavailable(monkeypatch):
    """Nếu CUDA lỗi (vd. Error 304) khiến torch.cuda.is_available()=False, phải fallback sang cpu."""
    import types
    from api.services.vision import _resolve_vision_device

    fake_torch_off = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch_off)
    assert _resolve_vision_device("cuda") == "cpu"
    assert _resolve_vision_device("0") == "cpu"
    assert _resolve_vision_device("cpu") == "cpu"

    fake_torch_on = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake_torch_on)
    assert _resolve_vision_device("cuda") == "cuda"
    assert _resolve_vision_device("0") == "0"


def test_fashn_progress_ticker_advances_monotonically_and_stops(settings, tmp_path, monkeypatch):
    """Tiến trình VTON_RENDER tăng đều trong khi chờ FASHN và không vượt ngưỡng trước khi tải ảnh."""
    settings.vton_provider = "fashn_v16"
    settings.fal_key = "real-fal-test-key"
    settings.fashn_mode = "performance"

    class _SlowFalClient(_FakeFalClient):
        def subscribe(self, endpoint: str, *, arguments: dict, with_logs: bool = False, on_queue_update=None):
            self.calls.append((endpoint, arguments))
            if on_queue_update:
                on_queue_update(self.InProgress([]))
            time.sleep(1.1)
            return self.response

    monkeypatch.setitem(sys.modules, "fal_client", _SlowFalClient())
    person_p = tmp_path / "person.png"
    garment_p = tmp_path / "garment.png"
    Image.new("RGB", (256, 384), "white").save(person_p)
    Image.new("RGB", (256, 384), "pink").save(garment_p)

    events = []
    with patch("api.services.vton_providers._download_result_image", return_value=Image.new("RGB", (864, 1296), "pink")):
        render_vton(person_p, garment_p, "upper_body", {}, settings, progress_cb=lambda pct, st, msg: events.append((pct, st)))

    pcts = [p for p, _ in events]
    assert pcts == sorted(pcts)
    render_pcts = [p for p, st in events if st == "VTON_RENDER"]
    assert len(render_pcts) >= 2 and max(render_pcts) <= 80
    assert events[-1] == (84, "DOWNLOADING")


def test_outerwear_classification_matches_real_catalog_without_false_positives():
    """Nhận diện đúng gile/blazer/cardigan/jacket (kể cả khi subtype bị gắn long_sleeved_shirt) và loại trừ áo thun không tay / áo giả vest / đầm."""
    assert classify_outerwear_kind("upper_body", {"productName": "ÁO GILE TUYTXI 2 LỚP CỔ TRÒN", "garmentSubtype": "vest"}) == "gile"
    assert classify_outerwear_kind("upper_body", {"productName": "ÁO GILE NỮ VẢI TUYTXI CỔ HAI VE LIỀN", "garmentSubtype": "vest"}) == "gile"
    assert classify_outerwear_kind("upper_body", {"productName": "ÁO CARDIGAN SLIMME NỮ CỔ TRÒN ĐÓNG CÚC FORM FITTED", "garmentSubtype": "long_sleeved_shirt"}) == "cardigan"
    assert classify_outerwear_kind("upper_body", {"productName": "ÁO CARDIGAN DÁNG DÀI HỌA TIẾT", "garmentSubtype": "long_sleeved_shirt"}) == "cardigan"
    assert classify_outerwear_kind("upper_body", {"productName": "ÁO VEST NAM KẺ Ô FITTED", "garmentSubtype": "long_sleeved_shirt"}) == "blazer"
    assert classify_outerwear_kind("upper_body", {"productName": "ÁO BLAZER NAM KNITTING FORM REGULAR", "garmentSubtype": "long_sleeved_outwear"}) == "blazer"
    assert classify_outerwear_kind("upper_body", {"productName": "ÁO KHOÁC JEANS NAM", "garmentSubtype": "long_sleeved_outwear"}) == "jacket"
    assert classify_outerwear_kind("upper_body", {"productName": "ÁO VEST KHÔNG TAY NỮ", "garmentSubtype": "vest"}) == "gile"

    # Không nhận nhầm áo thun không tay (subtype=vest), áo giả vest phối sơ mi liền, áo hoodie hoặc đầm vest
    assert classify_outerwear_kind("upper_body", {"productName": "AIRISM COTTON ÁO THUN KHÔNG TAY", "garmentSubtype": "vest"}) is None
    assert classify_outerwear_kind("upper_body", {"productName": "ÁO XUÂN HÈ KIỂU 2 HÀNG CÚC PHỐI SƠ MI CỔ NƠ", "garmentSubtype": "long_sleeved_shirt"}) is None
    assert classify_outerwear_kind("upper_body", {"productName": "ÁO GIẢ VEST NỮ THANH LỊCH", "garmentSubtype": "long_sleeved_shirt"}) is None
    assert classify_outerwear_kind("upper_body", {"productName": "ÁO HOODIE NAM VẢI NỈ CHÂN CUA FORM BOXY", "garmentSubtype": "long_sleeved_shirt"}) is None
    assert classify_outerwear_kind("dress", {"productName": "Đầm vest nữ dáng dài", "garmentSubtype": "vest_dress"}) is None


def test_genlook_product_description_respects_outerwear_photo_neckline_and_translates_enums():
    """Genlook description giữ áo trong tự nhiên, KHÔNG ép rãnh chữ V trên áo cổ tròn và bỏ Subtype long_sleeved_shirt gây mâu thuẫn."""
    # 1. Áo gile đen cổ tròn không tay (SP00000001)
    title_gile, desc_gile = _build_genlook_product(
        "upper_body",
        {
            "productName": "ÁO GILE TUYTXI 2 LỚP CỔ TRÒN",
            "garmentSubtype": "vest",
            "colorName": "Đen",
            "material": "Vải tuytxi cao cấp",
            "pattern": "VAI_TRON",
            "catalogFit": "OM_SAT",
            "catalogLength": "AO_CROPTOP",
        },
    )
    assert title_gile == "ÁO GILE TUYTXI 2 LỚP CỔ TRÒN"
    assert "layered OVER" in desc_gile
    assert "armholes" in desc_gile
    assert "do not invent a V-neck" in desc_gile
    assert "OM_SAT" not in desc_gile and "slim fitted" in desc_gile
    assert "Subtype:" not in desc_gile

    # 2. Áo cardigan hồng cổ V (SP00000014) dù DB gắn long_sleeved_shirt
    _, desc_cardigan = _build_genlook_product(
        "upper_body",
        {
            "productName": "ÁO CARDIGAN DÁNG DÀI HỌA TIẾT",
            "garmentSubtype": "long_sleeved_shirt",
            "colorName": "Hồng pastel",
            "catalogFit": "SUONG_VUA",
            "catalogLength": "AO_DANG_DAI",
        },
    )
    assert "layered OVER" in desc_cardigan
    assert "do not turn a closed or round neckline into a V-neck" in desc_cardigan
    assert "long_sleeved_shirt" not in desc_cardigan
    assert "regular fit" in desc_cardigan and "longline" in desc_cardigan

    # 3. Áo blazer kẻ ô (SP00000067) dù DB gắn long_sleeved_shirt
    _, desc_blazer = _build_genlook_product(
        "upper_body",
        {
            "productName": "ÁO VEST NAM KẺ Ô FITTED",
            "garmentSubtype": "long_sleeved_shirt",
            "pattern": "KE_CARO",
            "catalogFit": "OM_SAT",
        },
    )
    assert "blazer" in desc_blazer.lower()
    assert "inner back lining" in desc_blazer
    assert "plaid/checkered" in desc_blazer
    assert "long_sleeved_shirt" not in desc_blazer

    # 4. Áo thun không tay (SP00000094) vẫn giữ Upper-body top thông thường
    _, desc_tank = _build_genlook_product(
        "upper_body",
        {
            "productName": "AIRISM COTTON ÁO THUN KHÔNG TAY",
            "garmentSubtype": "vest",
            "catalogFit": "SUONG_VUA",
        },
    )
    assert desc_tank.startswith("Upper-body top.")
    assert "layered OVER" not in desc_tank


def test_genlook_layer_mode_metadata_and_multi_product_outerwear_fallback(settings, tmp_path):
    """render_genlook gửi 2-product [inner_top, outerwear] cho áo khoác/vest và tự fallback 1-product khi Genlook trả 400."""
    import json

    import httpx

    settings.vton_provider = "genlook"
    settings.genlook_api_key = SecretStr("gk_layer_test")
    person_p = tmp_path / "person.png"
    garment_p = tmp_path / "garment.png"
    inner_p = tmp_path / "inner_top.png"
    Image.new("RGB", (256, 384), "white").save(person_p)
    Image.new("RGB", (256, 384), "beige").save(garment_p)
    Image.new("RGB", (256, 384), "navy").save(inner_p)

    sent_calls = []

    class _Resp:
        def __init__(self, payload, status_code=200):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    class _Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            if url.endswith("/images/upload"):
                return _Resp({"imageId": "ephemeral/p1"})
            body = json.loads(kwargs["data"]["data"])
            sent_calls.append((body, sorted((kwargs.get("files") or {}).keys()), dict(kwargs.get("headers") or {})))
            if body["products"][0]["title"] == "Existing inner base layer top" and kwargs["headers"].get("Idempotency-Key") == "TD_FALLBACK_SINGLE":
                return _Resp({"code": "VALIDATION_FAILED", "message": "single only"}, status_code=400)
            return _Resp({"generationId": "gen_outer_1", "status": "COMPLETED", "resultImageUrl": "https://storage.googleapis.com/g/ok.png"})

    with (
        patch.object(httpx, "Client", _Client),
        patch("api.services.vton_providers._download_result_image", return_value=Image.new("RGB", (800, 1200), "beige")),
    ):
        _, meta_vest = render_vton(
            person_p,
            garment_p,
            "upper_body",
            {
                "sessionId": "TD_LAYER_OK",
                "productName": "ÁO VEST NAM CAO CẤP FORM FITTED",
                "garmentSubtype": "long_sleeved_shirt",
                "innerTopPath": inner_p,
                "innerTopColor": "xanh navy",
            },
            settings,
        )
        _, meta_fallback = render_vton(
            person_p,
            garment_p,
            "upper_body",
            {
                "sessionId": "TD_FALLBACK_SINGLE",
                "productName": "ÁO VEST NAM CAO CẤP FORM FITTED",
                "garmentSubtype": "long_sleeved_shirt",
                "innerTopPath": inner_p,
            },
            settings,
        )
        _, meta_dress = render_vton(
            person_p,
            garment_p,
            "dress",
            {"productName": "Đầm midi xếp ly", "garmentSubtype": "long_sleeved_dress", "innerTopPath": inner_p},
            settings,
        )

    assert meta_vest["layerMode"] == "outerwear"
    assert meta_vest["outerwearKind"] == "blazer"
    assert meta_vest["usedInnerTopLayer"] is True
    first_body, first_files, _ = sent_calls[0]
    assert len(first_body["products"]) == 2
    assert first_body["products"][0]["images"] == [{"source": {"fileKey": "inner_top"}}]
    assert "xanh navy" not in first_body["products"][0]["description"]
    assert "cutout image" in first_body["products"][0]["description"]
    assert "layered OVER" in first_body["products"][1]["description"]
    assert first_files == ["inner_top", "product"]

    # Nhánh 400/VALIDATION_FAILED tự retry 1-product với Idempotency-Key hậu tố -single
    assert meta_fallback["usedInnerTopLayer"] is False
    retry_body, retry_files, retry_headers = sent_calls[2]
    assert len(retry_body["products"]) == 1
    assert retry_files == ["product"]
    assert retry_headers["Idempotency-Key"] == "TD_FALLBACK_SINGLE-single"

    # Đầm liền không dùng inner_top layering
    assert meta_dress["layerMode"] == "replace"
    assert meta_dress["usedInnerTopLayer"] is False
    assert "outerwearKind" not in meta_dress


def test_genlook_preserves_existing_bottom_via_two_product_and_falls_back_on_400(settings, tmp_path):
    """Áo peplum/sơ mi gửi 2-product [preserved_garment (váy xám gốc), target_top] và tự fallback 1-product khi Genlook trả 400."""
    import json

    import httpx

    settings.vton_provider = "genlook"
    settings.genlook_api_key = SecretStr("gk_preserve_test")
    person_p = tmp_path / "person.png"
    garment_p = tmp_path / "garment.png"
    skirt_p = tmp_path / "preserved_garment.png"
    Image.new("RGB", (256, 384), "white").save(person_p)
    Image.new("RGB", (256, 384), (244, 240, 232)).save(garment_p)
    Image.new("RGB", (256, 384), (72, 74, 78)).save(skirt_p)

    sent_calls = []

    class _Resp:
        def __init__(self, payload, status_code=200):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    class _Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            if url.endswith("/images/upload"):
                return _Resp({"imageId": "ephemeral/p_skirt"})
            body = json.loads(kwargs["data"]["data"])
            sent_calls.append((body, sorted((kwargs.get("files") or {}).keys()), dict(kwargs.get("headers") or {})))
            if len(body["products"]) == 2 and kwargs["headers"].get("Idempotency-Key") == "TD_PRESERVE_400":
                return _Resp({"code": "VALIDATION_FAILED", "message": "single only"}, status_code=400)
            return _Resp({"generationId": "gen_pres_1", "status": "COMPLETED", "resultImageUrl": "https://storage.googleapis.com/g/ok.png"})

    with (
        patch.object(httpx, "Client", _Client),
        patch("api.services.vton_providers._download_result_image", return_value=Image.new("RGB", (800, 1050), "white")),
    ):
        _, meta_ok = render_vton(
            person_p,
            garment_p,
            "upper_body",
            {
                "sessionId": "TD_PRESERVE_OK",
                "productName": "ÁO SƠ MI VẢI THÔ ỐP EO, XẾP NẾP TRANG TRÍ",
                "garmentSubtype": "short_sleeved_shirt",
                "preservedGarmentPath": skirt_p,
                "preservedGarmentColor": "xám",
                "preservedGarmentLabel": "skirt",
            },
            settings,
        )
        _, meta_400 = render_vton(
            person_p,
            garment_p,
            "upper_body",
            {
                "sessionId": "TD_PRESERVE_400",
                "productName": "ÁO SƠ MI VẢI THÔ ỐP EO, XẾP NẾP TRANG TRÍ",
                "garmentSubtype": "short_sleeved_shirt",
                "preservedGarmentPath": skirt_p,
                "preservedGarmentLabel": "skirt",
            },
            settings,
        )

    assert meta_ok["usedPreservedGarmentLayer"] is True
    ok_body, ok_files, _ = sent_calls[0]
    assert len(ok_body["products"]) == 2
    assert ok_body["products"][0]["images"] == [{"source": {"fileKey": "preserved_garment"}}]
    assert "skirt" in ok_body["products"][0]["title"].lower()
    assert "xám" not in ok_body["products"][0]["description"]
    assert "cutout image" in ok_body["products"][0]["description"]
    assert ok_body["products"][1]["title"] == "ÁO SƠ MI VẢI THÔ ỐP EO, XẾP NẾP TRANG TRÍ"
    assert ok_files == ["preserved_garment", "product"]

    assert meta_400["usedPreservedGarmentLayer"] is False
    retry_body, retry_files, retry_headers = sent_calls[2]
    assert len(retry_body["products"]) == 1
    assert retry_files == ["product"]
    assert retry_headers["Idempotency-Key"] == "TD_PRESERVE_400-single"


def test_split_two_piece_from_dress_mask_recovers_contrasting_skirt_without_splitting_solid_dress():
    """Tách chính xác áo trắng + chân váy xám đậm khi DeepFashion2 gom thành dress, nhưng không tách nhầm đầm liền 1 màu."""
    from api.services.vision import split_two_piece_from_dress_mask

    h, w = 500, 320
    two_piece = np.full((h, w, 3), (240, 240, 240), dtype=np.uint8)
    two_piece[120:260, 100:220] = (238, 238, 235)  # Áo thun trắng
    two_piece[260:400, 85:235] = (74, 76, 80)      # Chân váy xám than
    dress_mask = np.zeros((h, w), dtype=bool)
    dress_mask[120:260, 100:220] = True
    dress_mask[260:400, 85:235] = True

    split = split_two_piece_from_dress_mask(Image.fromarray(two_piece), dress_mask)
    assert split is not None
    top_m, bot_m = split
    true_skirt = np.zeros((h, w), dtype=bool)
    true_skirt[260:400, 85:235] = True
    iou = float((bot_m & true_skirt).sum()) / float((bot_m | true_skirt).sum())
    assert iou > 0.95
    assert int(top_m.sum()) > 10000

    # Đầm liền 1 màu (có độ sáng chuyển nhẹ) -> tuyệt đối không tách nhầm!
    solid_dress = np.full((h, w, 3), (240, 240, 240), dtype=np.uint8)
    solid_dress[120:260, 100:220] = (180, 95, 110)
    solid_dress[260:400, 85:235] = (172, 90, 106)
    assert split_two_piece_from_dress_mask(Image.fromarray(solid_dress), dress_mask) is None


def test_genlook_region_preservation_prompt_and_waist_mapping():
    """Description cho Genlook khóa chặt vùng giữ nguyên đồ gốc, xử lý áo peplum/ren và dịch LoaiCapQuan sạch."""
    _, desc_peplum = _build_genlook_product(
        "upper_body",
        {
            "productName": "Áo kiểu ren trắng kem dáng peplum tay phồng",
            "garmentSubtype": "short_sleeved_shirt",
            "colorName": "Trắng kem",
            "material": "Ren cotton",
            "catalogFit": "OM_SAT",
            "catalogLength": "AO_TIEU_CHUAN",
            "catalogWaist": "KHONG_AP_DUNG",
        },
        has_reference_image=True,
    )
    assert desc_peplum.startswith("Upper-body top.")
    assert "Top ONLY (NOT a dress" in desc_peplum
    assert "preserve the person's existing lower-body garment" in desc_peplum
    assert "do NOT recolor or whiten" in desc_peplum
    assert "Image 2 is a cropped silhouette/drape reference" in desc_peplum
    assert "KHONG_AP_DUNG" not in desc_peplum

    # SP00000019 thực tế trong seed.sql: "ÁO SƠ MI VẢI THÔ ỐP EO, XẾP NẾP TRANG TRÍ"
    _, desc_sp19 = _build_genlook_product(
        "upper_body",
        {
            "productName": "ÁO SƠ MI VẢI THÔ ỐP EO, XẾP NẾP TRANG TRÍ",
            "garmentSubtype": "short_sleeved_shirt",
            "material": "Vải Thô Cao Cấp: 85% Tencel, 15% Polyester",
            "catalogFit": "OM_SAT",
            "catalogLength": "AO_TIEU_CHUAN",
            "catalogWaist": "KHONG_AP_DUNG",
        },
    )
    assert "do NOT recolor or whiten" in desc_sp19

    _, desc_bottom = _build_genlook_product(
        "lower_body",
        {
            "productName": "Chân váy xếp ly cạp cao",
            "garmentSubtype": "skirt",
            "catalogWaist": "CAP_CAO",
            "catalogLength": "NGAN_TREN_GOI",
        },
    )
    assert "Bottom ONLY" in desc_bottom
    assert "preserve the person's existing upper-body shirt/top" in desc_bottom
    assert "Waist: high-waisted" in desc_bottom


def test_genlook_multipart_sends_cropped_reference_image_as_second_product_image(settings, tmp_path):
    """render_genlook gửi ảnh cutout (product) + ảnh ref đã crop (product_ref) trong cùng mảng products[0].images."""
    import json

    import httpx

    settings.vton_provider = "genlook"
    settings.genlook_api_key = SecretStr("gk_ref_test")
    person_p = tmp_path / "person.png"
    garment_p = tmp_path / "garment.png"
    ref_p = tmp_path / "reference.png"
    Image.new("RGB", (300, 500), "white").save(person_p)
    Image.new("RGB", (256, 384), "beige").save(garment_p)
    Image.new("RGB", (240, 320), "ivory").save(ref_p)

    captured = []

    class _Resp:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    class _Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, *, headers=None, files=None, data=None):
            captured.append((url, sorted((files or {}).keys()), data))
            if url.endswith("/images/upload"):
                return _Resp({"imageId": "ephemeral/p_ref"})
            return _Resp({"generationId": "gen_ref_1", "status": "COMPLETED", "resultImageUrl": "https://storage.googleapis.com/g/ok.png"})

    with (
        patch.object(httpx, "Client", _Client),
        patch("api.services.vton_providers._download_result_image", return_value=Image.new("RGB", (800, 1200), "beige")),
    ):
        _, meta = render_vton(
            person_p,
            garment_p,
            "upper_body",
            {"productName": "Áo ren peplum trắng", "referencePath": ref_p},
            settings,
        )

    assert meta["usedReferenceImage"] is True
    _, sync_files, sync_data = captured[1]
    assert sync_files == ["product", "product_ref"]
    body = json.loads(sync_data["data"])
    assert body["products"][0]["images"] == [
        {"source": {"fileKey": "product"}},
        {"source": {"fileKey": "product_ref"}},
    ]
    assert "Image 2 is a cropped silhouette/drape reference" in body["products"][0]["description"]


def test_crop_reference_with_masks_neutralizes_opposite_garment():
    """Crop ảnh mẫu --ref quanh áo và trung hòa phần quần/váy mẫu bên dưới để không gây nhiễu Genlook."""
    from api.services.vision import crop_reference_with_masks

    img = Image.new("RGB", (400, 600), (235, 235, 235))
    arr = np.asarray(img).copy()
    arr[100:280, 110:290] = (242, 235, 222)  # Áo trắng kem
    arr[280:520, 110:290] = (20, 40, 90)     # Quần/váy xanh đậm trên người mẫu ref
    ref_img = Image.fromarray(arr)

    target_mask = np.zeros((600, 400), dtype=bool)
    target_mask[100:280, 110:290] = True
    opposite_mask = np.zeros((600, 400), dtype=bool)
    opposite_mask[280:520, 110:290] = True

    cropped = crop_reference_with_masks(ref_img, target_mask, opposite_mask, "upper_body")
    assert cropped is not None
    # Chiều cao bị cắt gọn quanh áo, không mang theo toàn bộ quần/váy mẫu xuống tới y=520
    assert cropped.height < 260
    cropped_arr = np.asarray(cropped)
    # Không còn pixel màu xanh đậm (20, 40, 90) của quần/váy mẫu lọt trong vùng crop
    dark_navy_pixels = (cropped_arr[:, :, 0] < 60) & (cropped_arr[:, :, 2] > 60)
    assert int(dark_navy_pixels.sum()) == 0
    # Áo trắng kem (luma >= 185) phải được trung hòa quần/váy về xám trung tính (~168), KHÔNG tô trắng sáng 245!
    bottom_strip = cropped_arr[-3:, 80:160]
    assert int(bottom_strip.mean()) < 200


def test_extract_inner_top_and_bare_chest_vneck_guard_preserves_beige_blazer():
    """Tách áo trong chuẩn 3:4; bare-chest guard phát hiện ngực trần trong khe V kể cả bên cạnh ve vest màu be mà không chạm ve áo."""
    from api.services.vision import detect_and_restore_bare_chest_vneck, extract_inner_top_with_mask

    h, w = 600, 400
    orig = np.full((h, w, 3), (225, 225, 225), dtype=np.uint8)
    skin_rgb = (200, 166, 144)
    navy_rgb = (29, 34, 52)
    beige_lapel_rgb = (218, 211, 204)

    # Mặt + cổ người gốc (y=50..145, x=170..230)
    orig[50:145, 170:230] = skin_rgb
    # Áo thun xanh navy kín ngực (y=145..340, x=115..285)
    orig[145:340, 115:285] = navy_rgb
    upper_mask = np.zeros((h, w), dtype=bool)
    upper_mask[145:340, 115:285] = True

    extracted = extract_inner_top_with_mask(Image.fromarray(orig), upper_mask)
    assert extracted is not None and min(extracted.size) >= 128
    assert extract_inner_top_with_mask(Image.fromarray(orig), np.zeros((h, w), dtype=bool)) is None

    # Pose COCO giả lập: nose=0, shoulders=5/6, hips=11/12
    xy = np.zeros((17, 2), dtype=float)
    conf = np.zeros(17, dtype=float)
    xy[0], conf[0] = (200.0, 90.0), 0.95
    xy[5], conf[5] = (130.0, 150.0), 0.95
    xy[6], conf[6] = (270.0, 150.0), 0.95
    xy[11], conf[11] = (150.0, 340.0), 0.95
    xy[12], conf[12] = (250.0, 340.0), 0.95
    pose = {"xy": xy, "conf": conf}

    # Case 1: Genlook mặc vest màu be nhưng lột áo thun xanh navy thành rãnh chữ V ngực trần!
    bare_out = orig.copy()
    bare_out[145:340, 115:285] = beige_lapel_rgb
    for y in range(150, 245):
        half_w = max(2, int(round(26 * (1.0 - (y - 150) / 95.0))))
        bare_out[y, 200 - half_w : 200 + half_w] = skin_rgb

    restored_img, info = detect_and_restore_bare_chest_vneck(
        Image.fromarray(orig), Image.fromarray(bare_out), upper_mask, pose
    )
    assert info["bareChestDetected"] is True
    assert info["restored"] is True
    restored_arr = np.asarray(restored_img)
    # Tâm rãnh chữ V được phục hồi về áo thun xanh navy gốc!
    assert float(np.abs(restored_arr[180, 200].astype(float) - np.array(navy_rgb)).mean()) < 10.0
    # Ve vest màu be hai bên KHÔNG bị tô đè!
    assert float(np.abs(restored_arr[200, 150].astype(float) - np.array(beige_lapel_rgb)).mean()) < 5.0
    assert float(np.abs(restored_arr[200, 250].astype(float) - np.array(beige_lapel_rgb)).mean()) < 5.0

    # Case 2: Genlook giữ nguyên áo thun xanh navy trong khe V -> KHÔNG báo giả!
    good_out = orig.copy()
    good_out[145:340, 115:285] = beige_lapel_rgb
    for y in range(150, 245):
        half_w = max(2, int(round(26 * (1.0 - (y - 150) / 95.0))))
        good_out[y, 200 - half_w : 200 + half_w] = navy_rgb
    _, good_info = detect_and_restore_bare_chest_vneck(
        Image.fromarray(orig), Image.fromarray(good_out), upper_mask, pose
    )
    assert good_info["bareChestDetected"] is False

    # Case 3: Ảnh gốc vốn trần ngực (không mặc áo trong) -> KHÔNG tự bịa áo!
    shirtless_orig = orig.copy()
    shirtless_orig[145:340, 115:285] = skin_rgb
    _, shirtless_info = detect_and_restore_bare_chest_vneck(
        Image.fromarray(shirtless_orig), Image.fromarray(bare_out), upper_mask, pose
    )
    assert shirtless_info["bareChestDetected"] is False


def test_restore_preserved_region_pixels_fixes_bleached_skirt_keeping_peplum_hem():
    """Phục hồi trực tiếp chân váy xám bị tẩy trắng ($0) mà vẫn giữ nguyên vạt áo peplum trắng phía trên."""
    from api.services.vision import measure_preserved_region_bleed, restore_preserved_region_pixels

    base = np.full((500, 320, 3), (230, 225, 220), dtype=np.uint8)
    base[80:220, 90:230] = (28, 52, 92)      # Áo xanh navy gốc
    base[220:420, 80:240] = (162, 164, 168)  # Chân váy xám gốc
    skirt_mask = np.zeros((500, 320), dtype=bool)
    skirt_mask[220:420, 80:240] = True

    bleed_out = base.copy()
    bleed_out[80:275, 85:235] = (244, 240, 232)   # Áo peplum trắng phủ nhẹ 27% trên váy
    bleed_out[275:420, 80:240] = (245, 243, 238)  # Chân váy xám bị Genlook tẩy trắng!
    peplum_mask = np.zeros((500, 320), dtype=bool)
    peplum_mask[80:275, 85:235] = True

    restored_img, restore_info = restore_preserved_region_pixels(
        Image.fromarray(base), Image.fromarray(bleed_out), skirt_mask, peplum_mask, "upper_body"
    )
    assert restore_info["restored"] is True
    # Sau phục hồi, đo bleed lại phải sạch hoàn toàn (bleedDetected=False, medianDeltaE < 4)
    recheck = measure_preserved_region_bleed(
        Image.fromarray(base), restored_img, skirt_mask, peplum_mask, "upper_body"
    )
    assert recheck["bleedDetected"] is False
    assert recheck["medianDeltaE"] < 4.0
    # Vạt áo peplum trắng ở y=245 vẫn nguyên vẹn!
    restored_arr = np.asarray(restored_img)
    assert float(np.abs(restored_arr[245, 160].astype(float) - np.array([244, 240, 232])).mean()) < 5.0


def test_measure_preserved_region_bleed_catches_recolored_skirt_and_allows_peplum_overlap():
    """Phát hiện đúng lỗi chân váy xám bị Genlook đổi sang trắng, nhưng không báo giả khi gấu peplum chỉ phủ 25% trên."""
    from api.services.vision import measure_preserved_region_bleed

    # Ảnh gốc: áo xanh navy (y=80..220) + chân váy xám (y=220..420)
    base_arr = np.full((500, 320, 3), (230, 225, 220), dtype=np.uint8)
    base_arr[80:220, 90:230] = (28, 52, 92)
    base_arr[220:420, 80:240] = (162, 164, 168)
    person_img = Image.fromarray(base_arr)

    skirt_mask = np.zeros((500, 320), dtype=bool)
    skirt_mask[220:420, 80:240] = True

    # Case 1: Genlook bị bleed biến chân váy xám thành trắng kem
    bleed_arr = base_arr.copy()
    bleed_arr[80:250, 90:230] = (242, 238, 228)
    bleed_arr[220:420, 80:240] = (244, 242, 236)
    new_top_mask = np.zeros((500, 320), dtype=bool)
    new_top_mask[80:250, 90:230] = True
    bleed_res = measure_preserved_region_bleed(person_img, Image.fromarray(bleed_arr), skirt_mask, new_top_mask, "upper_body")
    assert bleed_res["bleedDetected"] is True
    assert bleed_res["reason"] == "preserved_region_color_bleed"
    assert bleed_res["medianDeltaE"] >= 18.0

    # Case 2: Genlook hợp nhất áo + váy thành đầm trắng (dress hallucination)
    dress_mask = np.zeros((500, 320), dtype=bool)
    dress_mask[80:420, 80:240] = True
    dress_res = measure_preserved_region_bleed(
        person_img,
        Image.fromarray(bleed_arr),
        skirt_mask,
        None,
        "upper_body",
        result_dress_mask=dress_mask,
        result_preserved_mask=None,
    )
    assert dress_res["bleedDetected"] is True
    assert dress_res["reason"] == "dress_hallucination"

    # Case 3: Kết quả Genlook TỐT — vạt peplum trắng phủ 25% phía trên chân váy, 75% dưới vẫn giữ nguyên màu xám
    good_arr = base_arr.copy()
    good_arr[80:270, 85:235] = (242, 238, 228)
    good_arr[270:420, 80:240] = (168, 170, 174)  # Sai lệch sáng nhẹ hoàn toàn bình thường
    good_top_mask = np.zeros((500, 320), dtype=bool)
    good_top_mask[80:270, 85:235] = True
    good_res = measure_preserved_region_bleed(person_img, Image.fromarray(good_arr), skirt_mask, good_top_mask, "upper_body")
    assert good_res["bleedDetected"] is False
    assert good_res["reason"] == "ok"


def test_pipeline_genlook_bleed_pixel_restore_and_dress_hallucination_fallback(settings, monkeypatch):
    """End-to-end: color bleed -> phục hồi pixel $0 không cần FAL_KEY; dress_hallucination -> fallback FASHN; outerwear -> inner top + guard."""
    settings.ai_mode = "real"
    settings.vton_provider = "genlook"
    settings.genlook_api_key = SecretStr("gk_live_test")
    settings.fal_key = None  # Không cần FAL_KEY cho $0 pixel restoration!
    pipeline = Pipeline(settings)

    # Ảnh gốc: áo xanh navy + chân váy xám
    person_arr = np.full((500, 320, 3), (230, 225, 220), dtype=np.uint8)
    person_arr[80:220, 90:230] = (28, 52, 92)
    person_arr[220:420, 80:240] = (162, 164, 168)
    p_buf = io.BytesIO()
    Image.fromarray(person_arr).save(p_buf, "PNG")
    person_asset = pipeline.assets.upload(p_buf.getvalue(), "person")
    garment_asset = pipeline.assets.upload(_png_bytes((256, 384), (242, 236, 226)), "garment")
    ref_asset = pipeline.assets.upload(_png_bytes((300, 500), (240, 234, 224)), "reference")

    skirt_mask = np.zeros((500, 320), dtype=bool)
    skirt_mask[220:420, 80:240] = True
    peplum_mask = np.zeros((500, 320), dtype=bool)
    peplum_mask[80:260, 85:235] = True

    monkeypatch.setattr(
        pipeline.vision,
        "validate_person",
        lambda img: {"accepted": True, "personFrame": "full_body", "simulated": False, "warnings": []},
    )
    monkeypatch.setattr(
        pipeline.vision,
        "crop_reference_for_category",
        lambda img, cat, subtype=None: Image.new("RGB", (200, 240), (240, 234, 224)),
    )

    bleed_mode = {"reason": "preserved_region_color_bleed"}

    def fake_check_bleed(person, out, cat, delta_e_threshold=16.0, return_masks=False):
        res = {
            "bleedDetected": True,
            "reason": bleed_mode["reason"],
            "medianDeltaE": 24.5,
            "changedRatio": 0.91,
            "evalPixels": 15000,
        }
        masks = {"origPreservedMask": skirt_mask, "resultTargetMask": peplum_mask}
        return (res, masks) if return_masks else res

    monkeypatch.setattr(pipeline.vision, "check_preserved_region_bleed", fake_check_bleed)

    genlook_calls = []

    def fake_render_vton(person_p, garment_p, category, metadata, cfg, progress_cb=None):
        genlook_calls.append(dict(metadata))
        bleached = person_arr.copy()
        bleached[80:420, 80:240] = (245, 243, 238)
        return Image.fromarray(bleached), {
            "provider": "genlook",
            "category": category,
            "usedReferenceImage": bool(metadata.get("referencePath")),
            "usedInnerTopLayer": bool(metadata.get("innerTopPath")),
        }

    fake_fal = _FakeFalClient()
    monkeypatch.setitem(sys.modules, "fal_client", fake_fal)
    monkeypatch.setattr("api.services.pipeline.render_vton", fake_render_vton)

    payload = {
        "sessionId": "TD_BLEED_RESTORE_01",
        "productId": "SP019",
        "variantId": "BT516",
        "personAssetId": person_asset["assetId"],
        "garmentAssetId": garment_asset["assetId"],
        "referenceAssetId": ref_asset["assetId"],
        "vtonCategory": "upper_body",
        "garmentSubtype": "short_sleeved_shirt",
        "garmentLength": "UNKNOWN",
        "catalogFit": "OM_SAT",
        "catalogLength": "AO_TIEU_CHUAN",
        "catalogWaist": "KHONG_AP_DUNG",
        "productName": "ÁO SƠ MI VẢI THÔ ỐP EO, XẾP NẾP TRANG TRÍ",
        "seed": 42,
    }
    job = pipeline.store.submit(
        "TRY_ON",
        "TD_BLEED_RESTORE_01",
        payload,
        [person_asset["assetId"], garment_asset["assetId"], ref_asset["assetId"]],
        "real",
        20,
    )
    result = pipeline.run(job)
    assert len(genlook_calls) == 1
    assert genlook_calls[0].get("referencePath") is not None
    assert genlook_calls[0].get("preservedGarmentPath") is None
    assert genlook_calls[0].get("innerTopPath") is None
    assert len(fake_fal.calls) == 0  # Không tốn gọi FASHN khi pixel restoration đã xử lý!
    assert result["provider"]["provider"] == "genlook"
    assert result["provider"]["bleedGuard"]["pixelRestoreApplied"] is True
    assert result["provider"]["bleedGuard"]["fallbackApplied"] is False

    # Case 2: dress_hallucination + có FAL_KEY -> auto fallback sang FASHN segmentation_free=False
    settings.fal_key = SecretStr("fal_fallback_test")
    bleed_mode["reason"] = "dress_hallucination"
    job2 = pipeline.store.submit(
        "TRY_ON",
        "TD_DRESS_HALLUCINATION_02",
        {**payload, "sessionId": "TD_DRESS_HALLUCINATION_02"},
        [person_asset["assetId"], garment_asset["assetId"], ref_asset["assetId"]],
        "real",
        20,
    )
    with patch("api.services.vton_providers._download_result_image", return_value=Image.new("RGB", (864, 1296), (170, 172, 175))):
        result2 = pipeline.run(job2)
    assert len(fake_fal.calls) == 1
    _, fashn_args = fake_fal.calls[0]
    assert fashn_args["category"] == "tops"
    assert fashn_args["segmentation_free"] is False
    assert result2["provider"]["provider"] == "fashn_v16"
    assert result2["provider"]["fallbackFrom"] == "genlook"
    assert result2["provider"]["bleedGuard"]["fallbackApplied"] is True

    # Case 3: Opt-in outerwear 2-product (ÁO VEST NAM) -> tách innerTopPath gửi Genlook + chạy guard_outerwear_inner_top
    settings.genlook_outerwear_layer_enabled = True
    guard_called = []
    monkeypatch.setattr(
        pipeline.vision,
        "extract_person_inner_top",
        lambda img: {"image": Image.new("RGB", (240, 320), (29, 34, 52)), "mask": np.ones((500, 320), dtype=bool), "label": "short_sleeved_shirt", "colorName": "xanh navy"},
    )
    monkeypatch.setattr(
        pipeline.vision,
        "guard_outerwear_inner_top",
        lambda person_img, out_img, orig_upper_mask=None: (
            guard_called.append(orig_upper_mask is not None) or (out_img, {"bareChestDetected": True, "restored": True, "reason": "outerwear_bare_chest_restored", "exposedPixels": 800})
        ),
    )
    monkeypatch.setattr(
        pipeline.vision,
        "check_preserved_region_bleed",
        lambda person, out, cat, delta_e_threshold=16.0, return_masks=False: (
            ({"bleedDetected": False, "reason": "ok"}, None) if return_masks else {"bleedDetected": False, "reason": "ok"}
        ),
    )
    job3 = pipeline.store.submit(
        "TRY_ON",
        "TD_OUTERWEAR_03",
        {**payload, "sessionId": "TD_OUTERWEAR_03", "productName": "ÁO VEST NAM CAO CẤP FORM FITTED", "garmentSubtype": "long_sleeved_shirt"},
        [person_asset["assetId"], garment_asset["assetId"], ref_asset["assetId"]],
        "real",
        20,
    )
    result3 = pipeline.run(job3)
    settings.genlook_outerwear_layer_enabled = False
    assert genlook_calls[-1].get("innerTopPath") is not None
    assert genlook_calls[-1].get("innerTopColor") == "xanh navy"
    assert result3["provider"]["usedInnerTopLayer"] is True
    assert result3["provider"]["outerwearGuard"]["restored"] is True
    assert guard_called == [True]

    # Case 4: Opt-in non-outerwear 2-product SP00000019 -> tách preservedGarmentPath (váy xám đậm), gửi Genlook 2-product,
    # và kể cả khi Genlook trả dress_hallucination mà không có FAL_KEY vẫn tự phục hồi pixel váy xám gốc!
    settings.genlook_preserve_bottom_layer_enabled = True
    settings.fal_key = None
    bleed_mode["reason"] = "dress_hallucination"
    received_orig_mask = []
    monkeypatch.setattr(
        pipeline.vision,
        "extract_person_preserved_garment",
        lambda img, cat: {
            "image": Image.new("RGB", (240, 320), (74, 76, 80)),
            "mask": skirt_mask,
            "label": "skirt",
            "colorName": "xám",
            "category": "lower_body",
        },
    )

    def fake_bleed_with_mask(person, out, cat, delta_e_threshold=16.0, return_masks=False, orig_preserved_mask=None):
        received_orig_mask.append(orig_preserved_mask is not None)
        res = {
            "bleedDetected": True,
            "reason": "dress_hallucination",
            "medianDeltaE": 58.9,
            "changedRatio": 1.0,
            "evalPixels": 20000,
        }
        masks = {"origPreservedMask": orig_preserved_mask, "resultTargetMask": peplum_mask}
        return (res, masks) if return_masks else res

    monkeypatch.setattr(pipeline.vision, "check_preserved_region_bleed", fake_bleed_with_mask)
    job4 = pipeline.store.submit(
        "TRY_ON",
        "TD_PEPLUM_PRESERVE_04",
        {**payload, "sessionId": "TD_PEPLUM_PRESERVE_04"},
        [person_asset["assetId"], garment_asset["assetId"], ref_asset["assetId"]],
        "real",
        20,
    )
    result4 = pipeline.run(job4)
    settings.genlook_preserve_bottom_layer_enabled = False
    assert genlook_calls[-1].get("preservedGarmentPath") is not None
    assert genlook_calls[-1].get("preservedGarmentColor") == "xám"
    assert genlook_calls[-1].get("preservedGarmentLabel") == "skirt"
    assert received_orig_mask == [True]
    assert result4["provider"]["bleedGuard"]["pixelRestoreApplied"] is True


def test_select_person_lower_garment_rejects_bare_leg_trousers_and_keeps_real_bottoms():
    """Filter out DeepFashion2 bare-leg trousers hallucinations while keeping real skirts, shorts, and trousers."""
    from api.services.vision import select_person_lower_garment

    h, w = 800, 440
    skin_rgb = (205, 168, 146)
    bg_rgb = (232, 228, 224)
    navy_rgb = (30, 50, 86)
    grey_skirt_rgb = (155, 152, 156)
    jeans_rgb = (78, 108, 146)
    beige_pants_rgb = (186, 174, 158)

    xy = np.zeros((17, 2), dtype=float)
    conf = np.zeros(17, dtype=float)
    xy[0], conf[0] = (220.0, 120.0), 0.95
    xy[5], conf[5] = (155.0, 210.0), 0.95
    xy[6], conf[6] = (285.0, 210.0), 0.95
    xy[11], conf[11] = (175.0, 420.0), 0.95
    xy[12], conf[12] = (265.0, 420.0), 0.95
    pose = {"xy": xy, "conf": conf, "box": np.array([120.0, 70.0, 320.0, 760.0])}

    def _base_person():
        arr = np.full((h, w, 3), bg_rgb, dtype=np.uint8)
        arr[80:195, 185:255] = skin_rgb   # Face + neck
        arr[200:360, 145:295] = navy_rgb  # Shirt
        return arr

    # Case 1: Full-body grey skirt + bare legs where fake trousers has higher confidence and 2x bbox area
    arr_skirt = _base_person()
    arr_skirt[355:500, 140:300] = grey_skirt_rgb
    arr_skirt[500:720, 170:270] = skin_rgb
    skirt_mask = np.zeros((h, w), dtype=bool)
    skirt_mask[355:500, 140:300] = True
    fake_trousers_mask = np.zeros((h, w), dtype=bool)
    fake_trousers_mask[495:720, 170:270] = True
    items_skirt = [
        ({"label": "skirt", "confidence": 0.85, "box": [140.0, 355.0, 300.0, 500.0]}, skirt_mask),
        ({"label": "trousers", "confidence": 0.88, "box": [150.0, 355.0, 290.0, 720.0]}, fake_trousers_mask),
    ]
    picked = select_person_lower_garment(Image.fromarray(arr_skirt), items_skirt, pose=pose)
    assert picked is not None and picked[0]["label"] == "skirt"

    # Case 2: Shorts + bare legs -> picks shorts over higher-conf fake trousers
    items_shorts = [
        ({"label": "shorts", "confidence": 0.83, "box": [140.0, 355.0, 300.0, 470.0]}, skirt_mask),
        ({"label": "trousers", "confidence": 0.86, "box": [150.0, 355.0, 290.0, 720.0]}, fake_trousers_mask),
    ]
    picked_shorts = select_person_lower_garment(Image.fromarray(arr_skirt), items_shorts, pose=pose)
    assert picked_shorts is not None and picked_shorts[0]["label"] == "shorts"

    # Case 3: Mini-dress + bare-leg trousers only -> returns None (do not treat bare legs as trousers)
    picked_dress_legs = select_person_lower_garment(
        Image.fromarray(arr_skirt),
        [({"label": "trousers", "confidence": 0.86, "box": [150.0, 355.0, 290.0, 720.0]}, fake_trousers_mask)],
        pose=pose,
    )
    assert picked_dress_legs is None

    # Case 4: Real blue jeans and real beige trousers covering hips -> keep trousers
    for pants_rgb in (jeans_rgb, beige_pants_rgb):
        arr_pants = _base_person()
        arr_pants[355:720, 155:285] = pants_rgb
        pants_mask = np.zeros((h, w), dtype=bool)
        pants_mask[355:720, 155:285] = True
        picked_pants = select_person_lower_garment(
            Image.fromarray(arr_pants),
            [({"label": "trousers", "confidence": 0.84, "box": [155.0, 355.0, 285.0, 720.0]}, pants_mask)],
            pose=pose,
        )
        assert picked_pants is not None and picked_pants[0]["label"] == "trousers"

    # Case 5: Real blue jeans under long tunic (hip_cov=0, non-skin fabric) -> still keep trousers
    arr_tunic = _base_person()
    arr_tunic[200:490, 140:300] = navy_rgb
    arr_tunic[490:720, 165:275] = jeans_rgb
    jeans_below_mask = np.zeros((h, w), dtype=bool)
    jeans_below_mask[490:720, 165:275] = True
    picked_tunic = select_person_lower_garment(
        Image.fromarray(arr_tunic),
        [({"label": "trousers", "confidence": 0.85, "box": [165.0, 490.0, 275.0, 720.0]}, jeans_below_mask)],
        pose=pose,
    )
    assert picked_tunic is not None and picked_tunic[0]["label"] == "trousers"


def test_measure_preserved_region_bleed_catches_lower_extension_and_skirt_to_shorts_shape_change():
    """Detect grey trouser extension onto bare legs and skirt-to-shorts shape drift without false positives."""
    from api.services.vision import measure_preserved_region_bleed

    h, w = 700, 360
    bg_rgb = (232, 228, 224)
    skin_rgb = (205, 168, 146)
    skirt_rgb = (155, 152, 156)
    top_rgb = (242, 238, 228)

    orig = np.full((h, w, 3), bg_rgb, dtype=np.uint8)
    orig[120:260, 110:250] = (30, 52, 90)
    orig[260:390, 100:260] = skirt_rgb
    orig[390:620, 130:230] = skin_rgb  # Bare legs below skirt

    skirt_mask = np.zeros((h, w), dtype=bool)
    skirt_mask[260:390, 100:260] = True
    new_top_mask = np.zeros((h, w), dtype=bool)
    new_top_mask[120:285, 105:255] = True
    pose = {"box": np.array([95.0, 60.0, 265.0, 650.0])}

    # Case 1: Same-color grey trouser strips hallucinated down bare legs below skirt
    ext_out = orig.copy()
    ext_out[120:285, 105:255] = top_rgb
    ext_out[390:610, 125:155] = (130, 130, 132)
    ext_out[390:610, 205:235] = (130, 130, 132)
    res_ext = measure_preserved_region_bleed(
        Image.fromarray(orig),
        Image.fromarray(ext_out),
        skirt_mask,
        new_top_mask,
        "upper_body",
        pose=pose,
    )
    assert res_ext["bleedDetected"] is True
    assert res_ext["reason"] == "lower_garment_extension"

    # Case 2: Grey pleated skirt morphed into tighter grey shorts (shape change, moderate deltaE)
    shorts_out = orig.copy()
    shorts_out[120:285, 105:255] = top_rgb
    shorts_out[285:390, 100:130] = bg_rgb  # Flared left skirt edge erased
    shorts_out[285:390, 230:260] = bg_rgb  # Flared right skirt edge erased
    shorts_out[285:390, 130:230] = (135, 135, 138)
    res_shape = measure_preserved_region_bleed(
        Image.fromarray(orig),
        Image.fromarray(shorts_out),
        skirt_mask,
        new_top_mask,
        "upper_body",
        orig_preserved_label="skirt",
        result_preserved_label="shorts",
        pose=pose,
    )
    assert res_shape["bleedDetected"] is True
    assert res_shape["reason"] == "preserved_region_shape_changed"

    # Case 3: Clean result — skirt and bare legs preserved -> ok
    good_out = orig.copy()
    good_out[120:285, 105:255] = top_rgb
    res_good = measure_preserved_region_bleed(
        Image.fromarray(orig),
        Image.fromarray(good_out),
        skirt_mask,
        new_top_mask,
        "upper_body",
        orig_preserved_label="skirt",
        result_preserved_label="skirt",
        pose=pose,
    )
    assert res_good["bleedDetected"] is False
    assert res_good["reason"] == "ok"


def test_restore_preserved_region_pixels_cleans_below_skirt_trouser_strips_without_restoring_old_sleeves():
    """Restore both original skirt and bare legs below it without bringing back old blue long sleeves on forearms."""
    from api.services.vision import restore_preserved_region_pixels

    h, w = 700, 360
    bg_rgb = (232, 228, 224)
    skin_rgb = (205, 168, 146)
    blue_sleeve_rgb = (28, 52, 92)
    grey_skirt_rgb = (155, 152, 156)
    white_peplum_rgb = (244, 240, 232)
    hallucinated_grey = (120, 122, 125)

    orig = np.full((h, w, 3), bg_rgb, dtype=np.uint8)
    orig[120:270, 115:245] = blue_sleeve_rgb  # Old blue torso
    orig[150:350, 82:112] = blue_sleeve_rgb   # Old blue left long sleeve beside skirt
    orig[150:350, 248:278] = blue_sleeve_rgb  # Old blue right long sleeve beside skirt
    orig[270:390, 115:245] = grey_skirt_rgb   # Original grey pleated skirt
    orig[390:610, 140:220] = skin_rgb         # Original bare legs
    orig[610:645, 140:220] = (248, 248, 248)  # Original white socks

    orig_upper_mask = np.zeros((h, w), dtype=bool)
    orig_upper_mask[120:270, 115:245] = True
    orig_upper_mask[150:350, 82:112] = True
    orig_upper_mask[150:350, 248:278] = True
    skirt_mask = np.zeros((h, w), dtype=bool)
    skirt_mask[270:390, 115:245] = True

    # Output: white short-sleeve peplum + bare forearms + altered shorts + grey trouser strips & cuffs on legs/socks
    out = orig.copy()
    out[120:305, 110:250] = white_peplum_rgb  # New peplum hem overlaps top ~29% of skirt
    out[220:350, 82:112] = skin_rgb           # New bare left forearm (old blue sleeve removed)
    out[220:350, 248:278] = skin_rgb          # New bare right forearm
    out[305:390, 115:245] = hallucinated_grey
    out[390:640, 130:155] = hallucinated_grey  # Left grey trouser strip + cuff
    out[390:640, 205:230] = hallucinated_grey  # Right grey trouser strip + cuff

    new_top_mask = np.zeros((h, w), dtype=bool)
    new_top_mask[120:305, 110:250] = True
    pose = {"box": np.array([80.0, 60.0, 280.0, 660.0])}

    restored_img, info = restore_preserved_region_pixels(
        Image.fromarray(orig),
        Image.fromarray(out),
        skirt_mask,
        new_top_mask,
        "upper_body",
        orig_upper_mask=orig_upper_mask,
        pose=pose,
    )
    assert info["restored"] is True
    arr = np.asarray(restored_img)
    # 1. Original grey skirt restored cleanly below peplum hem
    assert float(np.abs(arr[360, 180].astype(float) - np.array(grey_skirt_rgb)).mean()) < 5.0
    # 2. Hallucinated grey trouser strips on bare legs & socks erased back to original pixels
    assert float(np.abs(arr[500, 145].astype(float) - np.array(skin_rgb)).mean()) < 5.0
    assert float(np.abs(arr[625, 145].astype(float) - np.array([248, 248, 248])).mean()) < 5.0
    # 3. White peplum hem preserved
    assert float(np.abs(arr[290, 180].astype(float) - np.array(white_peplum_rgb)).mean()) < 5.0
    # 4. New bare forearms preserved (old blue long sleeves MUST NOT come back!)
    assert float(np.abs(arr[310, 95].astype(float) - np.array(skin_rgb)).mean()) < 5.0
    assert float(np.abs(arr[310, 260].astype(float) - np.array(skin_rgb)).mean()) < 5.0


def test_default_genlook_settings_enforce_single_product_one_credit():
    """Default Genlook settings must send single-product payloads (1 credit) with $0 bleed guard active."""
    from api.core.config import Settings

    cfg = Settings(_env_file=None, ai_internal_api_key="x" * 40)
    assert cfg.genlook_preserve_bottom_layer_enabled is False
    assert cfg.genlook_outerwear_layer_enabled is False
    assert cfg.genlook_resolution == "default"
    assert cfg.genlook_bleed_guard_enabled is True


def test_measure_preserved_region_bleed_catches_chroma_hue_shift_for_both_upper_and_lower_body():
    """Detect coherent hue/chroma shifts (e.g. light blue -> mint green) at similar lightness without false positives."""
    from api.services.vision import measure_preserved_region_bleed

    h, w = 500, 320
    bg_rgb = (220, 220, 218)
    light_blue = (149, 171, 180)
    mint_green = (154, 186, 175)
    brighter_blue = (164, 186, 195)

    # Case 1 (upper_body): trying white top turns light-blue jeans into pastel mint green (dE < 16, chromaShift >= 8.5)
    orig_u = np.full((h, w, 3), bg_rgb, dtype=np.uint8)
    orig_u[60:220, 90:230] = (28, 40, 72)
    orig_u[220:460, 95:225] = light_blue
    jeans_mask = np.zeros((h, w), dtype=bool)
    jeans_mask[220:460, 95:225] = True
    top_mask = np.zeros((h, w), dtype=bool)
    top_mask[60:230, 90:230] = True

    mint_out_u = orig_u.copy()
    mint_out_u[60:230, 90:230] = (244, 244, 244)
    mint_out_u[220:460, 95:225] = mint_green
    res_u = measure_preserved_region_bleed(
        Image.fromarray(orig_u), Image.fromarray(mint_out_u), jeans_mask, top_mask, "upper_body"
    )
    assert res_u["bleedDetected"] is True
    assert res_u["reason"] == "preserved_region_color_bleed"
    assert res_u["chromaShift"] >= 8.5

    # Case 2 (lower_body): trying trousers turns light-blue shirt into pastel mint green
    orig_l = np.full((h, w, 3), bg_rgb, dtype=np.uint8)
    orig_l[60:240, 90:230] = light_blue
    orig_l[240:460, 95:225] = (45, 48, 52)
    shirt_mask = np.zeros((h, w), dtype=bool)
    shirt_mask[60:240, 90:230] = True
    pants_mask = np.zeros((h, w), dtype=bool)
    pants_mask[235:460, 95:225] = True

    mint_out_l = orig_l.copy()
    mint_out_l[60:240, 90:230] = mint_green
    mint_out_l[235:460, 95:225] = (75, 65, 58)
    res_l = measure_preserved_region_bleed(
        Image.fromarray(orig_l), Image.fromarray(mint_out_l), shirt_mask, pants_mask, "lower_body"
    )
    assert res_l["bleedDetected"] is True
    assert res_l["reason"] == "preserved_region_color_bleed"
    assert res_l["chromaShift"] >= 8.5

    # Case 3: Pure brightness/lighting shift (same blue hue, zero chroma shift) -> ok (no false positive)
    bright_out_u = orig_u.copy()
    bright_out_u[60:230, 90:230] = (244, 244, 244)
    bright_out_u[220:460, 95:225] = brighter_blue
    res_ok = measure_preserved_region_bleed(
        Image.fromarray(orig_u), Image.fromarray(bright_out_u), jeans_mask, top_mask, "upper_body"
    )
    assert res_ok["bleedDetected"] is False
    assert res_ok["reason"] == "ok"




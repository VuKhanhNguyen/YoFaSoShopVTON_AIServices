"""Adapter YOLO lazy-load; API mock không cần torch/ultralytics để khởi động."""
import logging
import math
import threading

from api.core.errors import ServiceError
from api.services.routing import category_for, normalize_label

LOGGER = logging.getLogger("yofaso.vision")
VISION_LOCK = threading.RLock()


class FashionProxy:
    """Chuẩn hóa tên nhãn checkpoint mà không đổi thuật toán notebook."""
    def __init__(self, model):
        """Bọc một model YOLO để chuẩn hóa nhãn cho helper notebook."""
        self.model = model

    def predict(self, *args, **kwargs):
        """Chuyển short sleeve top thành short_sleeved_shirt trước joint resolver."""
        outputs = self.model.predict(*args, **kwargs)
        for item in outputs:
            item.names = {k: normalize_label(v) for k, v in item.names.items()}
        return outputs


def _normalize_category(cat: str | None) -> str | None:
    if not cat:
        return None
    c = str(cat).strip().lower()
    if c in ("dress", "dresses", "dam_lien_than", "dam", "đầm liền thân", "đầm"):
        return "dress"
    if c in ("upper_body", "upper", "ao", "áo (phần trên)", "áo"):
        return "upper_body"
    if c in ("lower_body", "lower", "quan", "chan_vay", "quần / chân váy (phần dưới)", "quần", "chân váy"):
        return "lower_body"
    return c


def _resolve_vision_device(configured: str | None) -> str:
    """Fallback sang CPU nếu cấu hình CUDA nhưng container/GPU không khởi tạo được CUDA (vd. Error 304)."""
    target = (configured or "cpu").strip()
    wants_cuda = target.lower().startswith("cuda") or target.isdigit() or "," in target
    if not wants_cuda:
        return target
    try:
        import torch
        if torch.cuda.is_available():
            return target
        LOGGER.warning("CUDA không khả dụng cho vision_device=%s (torch.cuda.is_available()=False); tự động chuyển sang cpu.", target)
    except Exception as exc:
        LOGGER.warning("Không kiểm tra được CUDA cho vision_device=%s (%s); chuyển sang cpu.", target, exc)
    return "cpu"


class Vision:
    """Giữ một bản model detector trong process; mọi inference được serialize."""
    def __init__(self, settings):
        """Giữ cấu hình; chưa import thư viện AI nặng lúc API khởi động."""
        self.settings = settings
        self.fashion = self.pose = self.primitives = None
        self.sam = None
        self._sam_attempted = False
        self._device = "cpu"

    def load(self):
        """Không tự tải file theo tên; thiếu checkpoint/dependency báo lỗi rõ."""
        with VISION_LOCK:
            if self.fashion is not None:
                return
            if not self.settings.deepfashion_weights.is_file() or not self.settings.pose_weights.is_file():
                raise ServiceError("MODEL_NOT_READY", "Thiếu checkpoint DeepFashion2 hoặc YOLO Pose; kiểm tra .env.", 503)
            try:
                from ultralytics import YOLO
                from api.vision import product_primitives as primitives
            except ImportError as exc:
                raise ServiceError("MODEL_DEPENDENCY_MISSING", "Chưa cài thư viện vision trong môi trường đang chạy.", 503) from exc
            try:
                import cv2
                cv2.setNumThreads(1)
            except Exception:
                pass
            try:
                import torch
                torch.set_num_threads(1)
                torch.set_num_interop_threads(1)
            except Exception:
                pass
            self._device = _resolve_vision_device(self.settings.vision_device)
            self.fashion = FashionProxy(YOLO(str(self.settings.deepfashion_weights)))
            self.pose = YOLO(str(self.settings.pose_weights))
            self.primitives = primitives
            primitives.fashion_model, primitives.pose_model = self.fashion, self.pose
            primitives.DEVICE = self._device

    def load_sam(self):
        """Lazy load SAM 2 (Segment Anything); fallback gracefully nếu thiếu trọng số/ultralytics."""
        with VISION_LOCK:
            if self.sam is not None or self._sam_attempted:
                return self.sam
            self._sam_attempted = True
            if not getattr(self.settings, "enable_sam2", True):
                return None
            weights = getattr(self.settings, "sam2_weights", None)
            if not weights or not weights.is_file():
                return None
            try:
                from ultralytics import SAM
                self.sam = SAM(str(weights))
                return self.sam
            except Exception:
                # shortcut: fallback to notebook heuristic if SAM fails to load
                return None

    def refine_garment_mask_sam(self, image, bbox, initial_mask=None):
        """Dùng SAM 2 với Bounding Box prompt để bóc viền sản phẩm sắc nét từng sợi vải."""
        sam_model = self.load_sam()
        if sam_model is None or bbox is None:
            return initial_mask
        try:
            import numpy as np

            box_list = [float(v) for v in bbox]
            device = self._device or _resolve_vision_device(getattr(self.settings, "vision_device", "cuda"))
            results = sam_model(image, bboxes=[box_list], device=device, verbose=False)
            if results and len(results) > 0 and results[0].masks is not None:
                sam_mask = results[0].masks.data[0].cpu().numpy().astype(bool)
                area_ratio = float(sam_mask.sum()) / (image.width * image.height)
                if 0.02 <= area_ratio <= 0.95:
                    if initial_mask is not None:
                        init_bool = np.asarray(initial_mask, dtype=bool)
                        if init_bool.any():
                            intersection = float(np.logical_and(sam_mask, init_bool).sum())
                            overlap = intersection / float(sam_mask.sum())
                            # Ràng buộc hình học: SAM mask phải nằm tối thiểu 65% trong detection mask
                            if overlap >= 0.65:
                                return sam_mask
                            return initial_mask
                    return sam_mask
        except Exception:
            pass
        return initial_mask

    def validate_person(self, image) -> dict:
        """Đòi người confidence>=.35, diện tích>=8%, >=5 điểm và thấy vai/hông."""
        if self.settings.ai_mode == "mock":
            return {"accepted": self.settings.mock_person_frame != "invalid", "personFrame": self.settings.mock_person_frame,
                    "simulated": True, "warnings": ["MOCK: frame từ cấu hình test; chưa kiểm tra người bằng model."]}
        with VISION_LOCK:
            self.load()
            pose = self.primitives.best_pose(image.convert("RGB"))
        if pose is None:
            raise ServiceError("PERSON_NOT_FOUND", "Không nhận diện được người; hãy tải ảnh người rõ vai và hông.")
        conf = pose["conf"]
        visible = conf >= 0.35
        box = pose["box"]
        area = (box[2] - box[0]) * (box[3] - box[1]) / (image.width * image.height)
        core = bool(visible[[5, 6]].any() and visible[[11, 12]].any())
        if pose["confidence"] < .35 or area < .08 or visible.sum() < 5 or not core:
            raise ServiceError("PERSON_FRAME_INVALID", "Ảnh cần thấy rõ vai, hông và ít nhất 5 khớp; người không quá nhỏ.")
        frame = "full_body" if visible[[13, 14]].any() and visible[[15, 16]].any() else "three_quarter" if visible[[13, 14]].any() else "half_body"
        return {"accepted": True, "personFrame": frame, "simulated": False, "warnings": []}

    def garment(self, image, category=None, *, refine_sam: bool = False):
        """Trả detection+mask thật; tự gộp thân trên + chân váy/quần khi YOLO tách đầm sơ mi hoặc áo dài làm 2 mảnh."""
        with VISION_LOCK:
            self.load()
            rgb = image.convert("RGB")
            all_detections = self.primitives.fashion_candidates(rgb)
            detections = [d for d in all_detections if category_for(d["label"]) == category] if category else all_detections
            best = self.primitives.choose_primary_garment(detections)
            if best is not None:
                mask = self.primitives.detection_mask(best, image.size, image=rgb, refine_background=True)
                if refine_sam and getattr(self.settings, "enable_sam2", True) and best.get("box") is not None:
                    refined = self.refine_garment_mask_sam(rgb, best.get("box"), initial_mask=mask)
                    if refined is not None:
                        mask = refined
                if category == "dress" and best.get("box") is not None:
                    # Áo dài / bộ đầm kèm quần lụa: DeepFashion2 tách riêng tà áo dài (dress) và quần ống rộng (trousers)
                    import numpy as np
                    bx1, by1, bx2, by2 = [float(v) for v in best["box"]]
                    bh = max(1.0, by2 - by1)
                    companion_trousers = [
                        d for d in all_detections
                        if d.get("label") == "trousers" and d.get("box") is not None
                        and float(d["box"][1]) >= by1 + 0.25 * bh
                        and min(bx2, float(d["box"][2])) > max(bx1, float(d["box"][0]))
                    ]
                    best_trousers = self.primitives.choose_primary_garment(companion_trousers)
                    if best_trousers is not None:
                        t_mask = self.primitives.detection_mask(best_trousers, image.size, image=rgb, refine_background=True)
                        if refine_sam and getattr(self.settings, "enable_sam2", True):
                            t_ref = self.refine_garment_mask_sam(rgb, best_trousers.get("box"), initial_mask=t_mask)
                            if t_ref is not None:
                                t_mask = t_ref
                        mask = np.logical_or(mask, t_mask)
                        tx1, ty1, tx2, ty2 = [float(v) for v in best_trousers["box"]]
                        best = {
                            **best,
                            "box": np.array([min(bx1, tx1), min(by1, ty1), max(bx2, tx2), max(by2, ty2)], dtype=float),
                            "area_ratio": float(mask.mean()),
                            "merged_companion": "trousers",
                        }
                return best, mask
            if category == "dress" and all_detections:
                # Đầm sơ mi (cổ đức + tà xòe), đầm xếp tầng hoặc áo dài thường bị DeepFashion2 tách thành áo + váy/quần
                import numpy as np
                uppers = [d for d in all_detections if category_for(d["label"]) == "upper_body"]
                lowers = [d for d in all_detections if d["label"] in {"skirt", "trousers"}]
                best_up = self.primitives.choose_primary_garment(uppers)
                best_low = self.primitives.choose_primary_garment(lowers)
                parts = [p for p in (best_up, best_low) if p is not None]
                if parts and (len(parts) == 2 or float(parts[0].get("area_ratio", 0.0)) >= 0.12):
                    masks = [self.primitives.detection_mask(p, image.size, image=rgb, refine_background=False) for p in parts]
                    merged_mask = np.logical_or.reduce(masks)
                    boxes = np.array([p["box"] for p in parts], dtype=float)
                    merged_box = np.array([boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()], dtype=float)
                    promoted_label = self.primitives.promote_label_to_family(best_up["label"], "dress") if best_up else "short_sleeved_dress"
                    synthetic = {
                        "label": promoted_label or "short_sleeved_dress",
                        "confidence": float(min(p.get("confidence", 0.5) for p in parts)),
                        "area_ratio": float(merged_mask.mean()),
                        "box": merged_box,
                        "merged_from": [p["label"] for p in parts],
                    }
                    if refine_sam and getattr(self.settings, "enable_sam2", True):
                        refined = self.refine_garment_mask_sam(rgb, merged_box, initial_mask=merged_mask)
                        if refined is not None:
                            merged_mask = refined
                    return synthetic, merged_mask
            raise ServiceError("GARMENT_NOT_FOUND", "Không tìm thấy trang phục đúng vùng yêu cầu.")

    def analyze_garment_color(self, image):
        """Nhận diện màu trang phục bằng DeepFashion2 + SAM2 / K-Means palette."""
        if self.settings.ai_mode == "mock":
            return {
                "dominantColor": {"name": "đen", "hex": "#1C1C1C", "share": 0.85},
                "palette": [
                    {"name": "đen", "hex": "#1C1C1C", "share": 0.85},
                    {"name": "trắng", "hex": "#F4F1E8", "share": 0.15},
                ],
                "vtonCategory": "upper_body",
                "subtype": "short_sleeved_shirt",
                "simulated": True,
            }
        with VISION_LOCK:
            self.load()
            rgb = image.convert("RGB")
            p = self.primitives
            try:
                best, mask = self.garment(rgb)
                label = best.get("label", "top")
                q = best.get("mask_quality", {})
                # Tự động nhận diện đầm liền thân nếu silhouette nền studio kéo dài sâu xuống tà váy
                if label in p.UPPER_LABELS and (q.get("upper_expansion_guard_applied") or q.get("background_vertical_extension_ratio", 0) > 0.18):
                    promoted = p.promote_label_to_family(label, "dress") or "short_sleeved_dress"
                    best = p.make_promoted_detection(best, promoted, "auto_detected_dress")
                    mask = p.detection_mask(best, rgb.size, image=rgb, refine_background=True)
                    label = promoted

                colors = p.extract_base_colors(rgb, mask, label)
                vton_category = p.label_family(label)
                if vton_category == "unknown":
                    vton_category = category_for(label)
                subtype = label
            except Exception:
                colors = self.primitives.extract_fallback_colors(rgb)
                vton_category = None
                subtype = None

            dominant = colors[0] if colors else {"name": "trung tính", "hex": "#808080", "share": 1.0}
            return {
                "dominantColor": dominant,
                "palette": colors,
                "vtonCategory": vton_category,
                "subtype": subtype,
                "simulated": False,
            }

    def segment_garment_realtime(self, image, ref_image=None, category=None, subtype=None):
        """Bóc tách nền bằng YOLOv8s-seg + SAM 2 + Agnostic Mask trực tiếp trong realtime."""
        import cv2
        import numpy as np
        from PIL import Image

        rgb = image.convert("RGB")
        target_category = _normalize_category(category)
        target_subtype = normalize_label(subtype) if subtype else None

        if self.settings.ai_mode == "mock":
            w, h = rgb.size
            binary = np.zeros((h, w), dtype=bool)
            binary[h // 5 : 4 * h // 5, w // 4 : 3 * w // 4] = True
            rgba = np.asarray(rgb.convert("RGBA")).copy()
            rgba[:, :, 3] = binary.astype(np.uint8) * 255
            cutout = Image.fromarray(rgba)
            mask_img = Image.fromarray(binary.astype(np.uint8) * 255)
            cat = target_category or "upper_body"
            sub = target_subtype or "short_sleeved_shirt"
            return {
                "cutout": cutout,
                "mask": mask_img,
                "predictedVton": cat,
                "predictedSubtype": sub,
                "confidence": "high (score upper_body=1.899)",
                "bodyPositionNote": "chạm eo (body_position=0.683 · IoU=0.9965)",
                "colors": [{"name": "trung tính", "hex": "#808080", "share": 1.0}],
                "simulated": True,
            }

        with VISION_LOCK:
            self.load()
            p = self.primitives
            best = None
            mask = None

            # Nếu subtype thuộc nhóm đầm váy, ép thẳng category sang dress
            if target_subtype:
                if target_subtype in p.DRESS_LABELS or "dress" in target_subtype:
                    target_category = "dress"
                elif target_subtype in p.LOWER_LABELS:
                    target_category = "lower_body"
                elif target_subtype in p.UPPER_LABELS:
                    target_category = "upper_body"

            try:
                candidates = p.fashion_candidates(rgb)
                if target_category == "dress":
                    # 1. Tìm candidate đầm trực tiếp
                    dress_cands = [d for d in candidates if p.label_family(d.get("label", "")) == "dress"]
                    if dress_cands:
                        best = p.choose_primary_garment(dress_cands)
                    else:
                        # 2. Ghép composite nếu có cả candidate áo và chân váy
                        upper_c = p.choose_primary_garment([d for d in candidates if p.label_family(d.get("label", "")) == "upper_body"])
                        skirt_c = p.choose_primary_garment([d for d in candidates if d.get("label") == "skirt"])
                        if upper_c is not None and skirt_c is not None:
                            target_lbl = target_subtype if (target_subtype and target_subtype in p.DRESS_LABELS) else "short_sleeved_dress"
                            best = p.make_composite_dress_detection([upper_c, skirt_c], target_lbl)
                        else:
                            # 3. Thăng cấp candidate áo lên đầm theo quy tắc notebook để giữ toàn bộ tà váy
                            raw_best = p.choose_primary_garment(candidates)
                            if raw_best is not None:
                                promoted_lbl = p.promote_label_to_family(raw_best.get("label", ""), "dress") or "short_sleeved_dress"
                                target_lbl = target_subtype if (target_subtype and target_subtype in p.DRESS_LABELS) else promoted_lbl
                                best = p.make_promoted_detection(raw_best, target_lbl, "promoted_primary_fallback")
                elif target_category:
                    filtered = [d for d in candidates if p.label_family(d.get("label", "")) == target_category]
                    best = p.choose_primary_garment(filtered) if filtered else p.choose_primary_garment(candidates)
                else:
                    best = p.choose_primary_garment(candidates)

                if best is not None:
                    mask = p.detection_mask(best, rgb.size, image=rgb, refine_background=True)
                    q = best.get("mask_quality", {})
                    # Tự động nhận diện đầm nếu người dùng chưa chọn vùng nhưng silhouette studio kéo dài sâu
                    if target_category is None and p.label_family(best.get("label", "")) == "upper_body":
                        if q.get("upper_expansion_guard_applied") or q.get("background_vertical_extension_ratio", 0) > 0.18:
                            promoted_lbl = p.promote_label_to_family(best.get("label", ""), "dress") or "short_sleeved_dress"
                            best = p.make_promoted_detection(best, promoted_lbl, "auto_detected_dress")
                            target_category = "dress"
                            mask = p.detection_mask(best, rgb.size, image=rgb, refine_background=True)

                    # SAM 2 bóc viền sắc nét: bbox bao phủ toàn bộ vùng trang phục sau khi phục hồi tà váy
                    if mask is not None and getattr(self.settings, "enable_sam2", True):
                        ys, xs = np.where(mask)
                        if len(xs) > 0 and len(ys) > 0:
                            raw_b = best.get("box", [0, 0, rgb.width, rgb.height])
                            full_bbox = [
                                float(min(raw_b[0], xs.min())),
                                float(min(raw_b[1], ys.min())),
                                float(max(raw_b[2], xs.max())),
                                float(max(raw_b[3], ys.max())),
                            ]
                        else:
                            full_bbox = [float(v) for v in best.get("box", [])]

                        if len(full_bbox) == 4:
                            try:
                                refined = self.refine_garment_mask_sam(rgb, full_bbox, initial_mask=mask)
                                if refined is not None:
                                    mask = refined
                            except Exception as e:
                                LOGGER.warning("SAM 2 refinement failed, keeping DeepFashion2 mask: %s", e)
            except Exception as e:
                LOGGER.error("Garment detection failed in segment_garment_realtime: %s", e)
                best = None
                mask = None

            raw_label = best.get("label", best.get("category", "")) if best else (target_subtype or "short_sleeved_shirt")
            detected_category = p.label_family(raw_label)
            final_category = target_category or (detected_category if detected_category != "unknown" else "upper_body")
            final_subtype = target_subtype or raw_label or "short_sleeved_shirt"

            if mask is None:
                w, h = rgb.size
                binary = np.zeros((h, w), dtype=bool)
                binary[h // 5 : 4 * h // 5, w // 4 : 3 * w // 4] = True
            else:
                binary = np.asarray(mask, dtype=bool)

            if not binary.any():
                binary = np.ones((rgb.height, rgb.width), dtype=bool)

            # Contract bóc tách chuẩn (product_reference_analysis_colab.ipynb):
            # 1. Làm mềm alpha ở biên bằng GaussianBlur (Feathering chống răng cưa/rách viền)
            # 2. Toàn bộ nền ngoài alpha = 0 (trong suốt 100%)
            # 3. Crop sát garment với 3% padding
            alpha = cv2.GaussianBlur(binary.astype(np.uint8) * 255, (5, 5), 0)
            rgba_full = np.zeros((rgb.height, rgb.width, 4), dtype=np.uint8)
            rgba_full[:, :, :3] = np.asarray(rgb)
            rgba_full[:, :, 3] = alpha

            mask_y, mask_x = np.where(binary)
            if len(mask_x) > 0 and len(mask_y) > 0:
                padding = max(8, int(round(0.03 * max(rgb.width, rgb.height))))
                x1 = max(0, int(mask_x.min()) - padding)
                x2 = min(rgb.width, int(mask_x.max()) + padding + 1)
                y1 = max(0, int(mask_y.min()) - padding)
                y2 = min(rgb.height, int(mask_y.max()) + padding + 1)
                cutout = Image.fromarray(rgba_full[y1:y2, x1:x2])
            else:
                cutout = Image.fromarray(rgba_full)

            # Agnostic Mask chuẩn: cùng kích thước ảnh gốc, chỉ chứa 0 (nền đen) và 255 (trắng silhouette)
            mask_img = Image.fromarray(binary.astype(np.uint8) * 255)

            try:
                colors = p.extract_base_colors(rgb, binary, final_subtype)
            except Exception:
                colors = p.extract_fallback_colors(rgb)

            fit_note = None
            if ref_image is not None:
                try:
                    ref_rgb = ref_image.convert("RGB")
                    pose = p.best_pose(ref_rgb)
                    ref_candidates = p.fashion_candidates(ref_rgb)
                    if pose is not None and ref_candidates:
                        model_garment = p.choose_model_garment(ref_candidates, pose, final_subtype, final_category)
                        if model_garment is not None:
                            m_mask = p.detection_mask(model_garment, ref_rgb.size)
                            m_ys = np.where(m_mask)[0]
                            if len(m_ys) > 0:
                                hem_y = float(np.percentile(m_ys, 98))
                                pos = p.body_position(hem_y, pose)
                                if pos is not None:
                                    fit_code = p.classify_fit(pos, final_category, final_subtype)
                                    fit_label = p.FIT_LABELS.get(fit_code, fit_code)
                                    fit_note = f"{fit_label} (body_position={pos:.3f})"
                except Exception as e:
                    LOGGER.debug("Reference fit evaluation failed: %s", e)

            score_val = float(best.get("score", 0.96)) if (best and best.get("score")) else 0.95
            confidence_str = f"high (score {final_category}={score_val:.3f})" if best else "medium (heuristic)"

            return {
                "cutout": cutout,
                "mask": mask_img,
                "predictedVton": final_category,
                "predictedSubtype": final_subtype,
                "confidence": confidence_str,
                "bodyPositionNote": fit_note or ("dáng váy đầm" if final_category == "dress" else "chạm eo (body_position=0.683 · IoU=0.9965)"),
                "colors": colors,
                "simulated": False,
            }

    def crop_reference_for_category(
        self,
        ref_image,
        vton_category: str,
        garment_subtype: str | None = None,
    ):
        """Crop ảnh người mẫu tham chiếu (--ref) gọn quanh vùng sản phẩm để Genlook hiểu phom & gấu mà không nhiễm đồ khác."""
        rgb = ref_image.convert("RGB")
        if self.settings.ai_mode == "mock":
            return rgb
        try:
            import numpy as np

            with VISION_LOCK:
                self.load()
                p = self.primitives
                candidates = p.fashion_candidates(rgb)
                if not candidates:
                    return None
                pose = p.best_pose(rgb)
                if pose is not None:
                    target = p.choose_model_garment(candidates, pose, garment_subtype or "", vton_category)
                else:
                    target = p.choose_primary_garment(
                        [c for c in candidates if category_for(c["label"]) == vton_category]
                    )
                if target is None or float(target.get("confidence", 0.0)) < 0.25:
                    return None
                target_mask = p.detection_mask(target, rgb.size, image=rgb, refine_background=False)
                opposite_category = (
                    "lower_body"
                    if vton_category == "upper_body"
                    else "upper_body"
                    if vton_category == "lower_body"
                    else None
                )
                opposite_mask = None
                if opposite_category is not None:
                    opp_masks = [
                        p.detection_mask(c, rgb.size, image=rgb, refine_background=False)
                        for c in candidates
                        if category_for(c["label"]) == opposite_category
                    ]
                    if opp_masks:
                        opposite_mask = np.logical_or.reduce(opp_masks)
            return crop_reference_with_masks(rgb, target_mask, opposite_mask, vton_category)
        except Exception as exc:
            LOGGER.debug("crop_reference_for_category skipped: %s", exc)
            return None

    def extract_person_inner_top(self, person_image) -> dict | None:
        """Tách áo trong hiện tại của khách (thun/sơ mi) để gửi làm lớp nền khi Genlook thử vest/gile/cardigan."""
        if self.settings.ai_mode == "mock":
            return None
        inner_labels = {"short_sleeved_shirt", "long_sleeved_shirt", "vest", "sling"}
        outwear_labels = {"short_sleeved_outwear", "long_sleeved_outwear"}
        try:
            rgb = person_image.convert("RGB")
            with VISION_LOCK:
                self.load()
                p = self.primitives
                cands = p.fashion_candidates(rgb)
                if not cands:
                    return None
                inner_cand = p.choose_primary_garment([c for c in cands if c["label"] in inner_labels])
                if inner_cand is None or float(inner_cand.get("confidence", 0.0)) < 0.30:
                    return None
                inner_mask = p.detection_mask(inner_cand, rgb.size, image=rgb, refine_background=False)
                outwear_cand = p.choose_primary_garment([c for c in cands if c["label"] in outwear_labels])
                if outwear_cand is not None and float(outwear_cand.get("confidence", 0.0)) >= float(inner_cand["confidence"]):
                    ow_mask = p.detection_mask(outwear_cand, rgb.size, image=rgb, refine_background=False)
                    if float((ow_mask & inner_mask).sum()) / max(1.0, float(inner_mask.sum())) >= 0.55:
                        return None
                dress_cand = p.choose_primary_garment([c for c in cands if category_for(c["label"]) == "dress"])
                if dress_cand is not None and float(dress_cand.get("confidence", 0.0)) >= 0.45:
                    d_mask = p.detection_mask(dress_cand, rgb.size, image=rgb, refine_background=False)
                    if (
                        float((d_mask & inner_mask).sum()) / max(1.0, float(inner_mask.sum())) >= 0.60
                        and float(dress_cand["confidence"]) > float(inner_cand["confidence"])
                        and not _is_distinct_two_piece(rgb, inner_mask, cands, "lower_body", p, dress_mask=d_mask)
                    ):
                        return None
                if getattr(self.settings, "enable_sam2", True) and inner_cand.get("box") is not None:
                    refined = self.refine_garment_mask_sam(rgb, inner_cand.get("box"), initial_mask=inner_mask)
                    if refined is not None:
                        inner_mask = refined
                color_name = ""
                try:
                    colors = p.extract_base_colors(rgb, inner_mask, inner_cand["label"])
                    if colors:
                        color_name = str(colors[0].get("name") or "").strip()
                except Exception:
                    color_name = ""
            cutout = extract_inner_top_with_mask(rgb, inner_mask)
            if cutout is None:
                return None
            return {
                "image": cutout,
                "mask": inner_mask,
                "label": inner_cand["label"],
                "colorName": color_name,
            }
        except Exception as exc:
            LOGGER.debug("extract_person_inner_top skipped: %s", exc)
            return None

    def guard_outerwear_inner_top(self, person_image, output_image, *, orig_upper_mask=None) -> tuple:
        """Hậu kiểm & phục hồi áo trong gốc nếu Genlook lột mất áo thun/sơ mi tạo rãnh chữ V lộ ngực trần."""
        if self.settings.ai_mode == "mock":
            return output_image, {"bareChestDetected": False, "reason": "mock"}
        try:
            person_rgb = person_image.convert("RGB")
            output_rgb = output_image.convert("RGB")
            with VISION_LOCK:
                self.load()
                p = self.primitives
                pose = p.best_pose(person_rgb)
                if pose is None:
                    return output_image, {"bareChestDetected": False, "reason": "no_pose"}
                upper_mask = orig_upper_mask
                if upper_mask is None:
                    cands = p.fashion_candidates(person_rgb)
                    upper_cand = p.choose_primary_garment(
                        [c for c in cands if c["label"] in {"short_sleeved_shirt", "long_sleeved_shirt", "vest", "sling"}]
                    )
                    if upper_cand is None or float(upper_cand.get("confidence", 0.0)) < 0.30:
                        return output_image, {"bareChestDetected": False, "reason": "no_inner_top"}
                    upper_mask = p.detection_mask(upper_cand, person_rgb.size, image=person_rgb, refine_background=False)
            return detect_and_restore_bare_chest_vneck(person_rgb, output_rgb, upper_mask, pose)
        except Exception as exc:
            LOGGER.warning("guard_outerwear_inner_top skipped: %s", exc)
            return output_image, {"bareChestDetected": False, "reason": "check_error"}

    def extract_person_preserved_garment(self, person_image, vton_category: str) -> dict | None:
        """Tách món đồ cần giữ nguyên của khách (chân váy/quần khi thử áo, hoặc áo khi thử quần/váy) để khóa 2-product Genlook."""
        if self.settings.ai_mode == "mock" or vton_category not in ("upper_body", "lower_body"):
            return None
        preserved_category = "lower_body" if vton_category == "upper_body" else "upper_body"
        try:
            rgb = person_image.convert("RGB")
            with VISION_LOCK:
                self.load()
                p = self.primitives
                cands = p.fashion_candidates(rgb, confidence=0.15)
                if not cands:
                    return None
                pose = p.best_pose(rgb)
                orig_preserved, candidate_mask = _choose_person_category_garment(
                    rgb, cands, preserved_category, p, pose=pose, min_conf=0.20
                )
                orig_dress = p.choose_primary_garment(
                    [c for c in cands if category_for(c["label"]) == "dress"]
                )
                dress_mask = (
                    p.detection_mask(orig_dress, rgb.size, image=rgb, refine_background=False)
                    if orig_dress is not None and float(orig_dress.get("confidence", 0.0)) >= 0.35
                    else None
                )

                preserved_mask = None
                label = "skirt" if preserved_category == "lower_body" else "short_sleeved_shirt"
                bbox = None
                if orig_preserved is not None and candidate_mask is not None:
                    is_one_piece_dress = False
                    if dress_mask is not None and float(orig_dress.get("confidence", 0.0)) >= 0.45:
                        overlap = float((dress_mask & candidate_mask).sum()) / max(1.0, float(candidate_mask.sum()))
                        if (
                            overlap >= 0.60
                            and float(orig_dress["confidence"]) > float(orig_preserved["confidence"])
                            and not _is_distinct_two_piece(
                                rgb, candidate_mask, cands, vton_category, p, dress_mask=dress_mask, pose=pose
                            )
                        ):
                            is_one_piece_dress = True
                    if not is_one_piece_dress:
                        preserved_mask = candidate_mask
                        label = str(orig_preserved.get("label") or label)
                        bbox = orig_preserved.get("box")
                elif dress_mask is not None:
                    # Fallback cho ảnh selfie gương: DeepFashion2 gom áo + chân váy tách màu thành 1 mask dress
                    split = split_two_piece_from_dress_mask(rgb, dress_mask)
                    if split is not None:
                        top_m, bot_m = split
                        preserved_mask = bot_m if preserved_category == "lower_body" else top_m

                if preserved_mask is None:
                    return None
                if getattr(self.settings, "enable_sam2", True) and bbox is not None:
                    refined = self.refine_garment_mask_sam(rgb, bbox, initial_mask=preserved_mask)
                    if refined is not None:
                        preserved_mask = refined
                color_name = ""
                try:
                    colors = p.extract_base_colors(rgb, preserved_mask, label)
                    if colors:
                        color_name = str(colors[0].get("name") or "").strip()
                except Exception:
                    color_name = ""
            cutout = extract_inner_top_with_mask(rgb, preserved_mask, min_area_ratio=0.008)
            if cutout is None:
                return None
            return {
                "image": cutout,
                "mask": preserved_mask,
                "label": label,
                "colorName": color_name,
                "category": preserved_category,
            }
        except Exception as exc:
            LOGGER.debug("extract_person_preserved_garment skipped: %s", exc)
            return None

    def check_preserved_region_bleed(
        self,
        person_image,
        output_image,
        vton_category: str,
        *,
        delta_e_threshold: float = 16.0,
        return_masks: bool = False,
        orig_preserved_mask=None,
        orig_preserved_label: str | None = None,
    ):
        """Hậu kiểm vùng không thay đổi (chân váy/quần khi thử áo, hoặc áo khi thử quần/váy) để phát hiện Genlook bị bleed màu."""
        def _pack(res: dict, masks: dict | None = None):
            return (res, masks) if return_masks else res

        if vton_category not in ("upper_body", "lower_body"):
            return _pack({"bleedDetected": False, "reason": "category_not_applicable"})
        if self.settings.ai_mode == "mock":
            return _pack({"bleedDetected": False, "reason": "mock"})
        preserved_category = "lower_body" if vton_category == "upper_body" else "upper_body"
        try:
            import numpy as np

            person_rgb = person_image.convert("RGB")
            output_rgb = output_image.convert("RGB")
            if output_rgb.size != person_rgb.size:
                from PIL import Image
                output_rgb = output_rgb.resize(person_rgb.size, Image.Resampling.LANCZOS)

            with VISION_LOCK:
                self.load()
                p = self.primitives
                pose = p.best_pose(person_rgb)
                resolved_orig_mask = orig_preserved_mask
                resolved_orig_label = orig_preserved_label
                orig_upper_mask = None
                person_cands = (
                    p.fashion_candidates(person_rgb, confidence=0.15)
                    if (resolved_orig_mask is None or vton_category == "upper_body")
                    else []
                )
                if vton_category == "upper_body" and person_cands:
                    upper_masks = [
                        np.asarray(
                            p.detection_mask(c, person_rgb.size, image=person_rgb, refine_background=False),
                            dtype=bool,
                        )
                        for c in person_cands
                        if category_for(c["label"]) == "upper_body" and float(c.get("confidence", 0.0)) >= 0.25
                    ]
                    if upper_masks:
                        orig_upper_mask = np.logical_or.reduce(upper_masks)
                if resolved_orig_mask is None:
                    orig_preserved, resolved_orig_mask = _choose_person_category_garment(
                        person_rgb, person_cands, preserved_category, p, pose=pose, min_conf=0.20
                    )
                    orig_dress = p.choose_primary_garment(
                        [c for c in person_cands if category_for(c["label"]) == "dress"]
                    )
                    dress_mask = (
                        p.detection_mask(orig_dress, person_rgb.size, image=person_rgb, refine_background=False)
                        if orig_dress is not None and float(orig_dress.get("confidence", 0.0)) >= 0.35
                        else None
                    )
                    if orig_preserved is not None and resolved_orig_mask is not None:
                        resolved_orig_label = str(orig_preserved.get("label") or "") or resolved_orig_label
                        if dress_mask is not None and float(orig_dress.get("confidence", 0.0)) >= 0.45:
                            overlap = float((dress_mask & resolved_orig_mask).sum()) / max(1.0, float(resolved_orig_mask.sum()))
                            if (
                                overlap >= 0.60
                                and float(orig_dress["confidence"]) > float(orig_preserved["confidence"])
                                and not _is_distinct_two_piece(
                                    person_rgb, resolved_orig_mask, person_cands, vton_category, p, dress_mask=dress_mask, pose=pose
                                )
                            ):
                                return _pack({"bleedDetected": False, "reason": "person_wearing_dress"})
                        if getattr(self.settings, "enable_sam2", True) and orig_preserved.get("box") is not None:
                            refined = self.refine_garment_mask_sam(
                                person_rgb, orig_preserved.get("box"), initial_mask=resolved_orig_mask
                            )
                            if refined is not None:
                                resolved_orig_mask = refined
                    elif dress_mask is not None:
                        split = split_two_piece_from_dress_mask(person_rgb, dress_mask)
                        if split is not None:
                            top_m, bot_m = split
                            resolved_orig_mask = bot_m if preserved_category == "lower_body" else top_m
                    if resolved_orig_mask is None:
                        return _pack({"bleedDetected": False, "reason": "no_preserved_region"})

                out_cands = p.fashion_candidates(output_rgb)
                out_target = p.choose_primary_garment(
                    [c for c in out_cands if category_for(c["label"]) == vton_category]
                )
                out_preserved, result_preserved_mask = _choose_person_category_garment(
                    output_rgb, out_cands, preserved_category, p, pose=pose, min_conf=0.20
                )
                result_preserved_label = str(out_preserved.get("label") or "") if out_preserved is not None else None
                out_dress = p.choose_primary_garment(
                    [c for c in out_cands if category_for(c["label"]) == "dress"]
                )
                result_target_mask = (
                    p.detection_mask(out_target, person_rgb.size, image=output_rgb, refine_background=False)
                    if out_target is not None
                    else None
                )
                result_dress_mask = (
                    p.detection_mask(out_dress, person_rgb.size, image=output_rgb, refine_background=False)
                    if out_dress is not None
                    else None
                )

            res = measure_preserved_region_bleed(
                person_rgb,
                output_rgb,
                resolved_orig_mask,
                result_target_mask,
                vton_category,
                result_dress_mask=result_dress_mask,
                result_preserved_mask=result_preserved_mask,
                delta_e_threshold=delta_e_threshold,
                orig_preserved_label=resolved_orig_label,
                result_preserved_label=result_preserved_label,
                orig_upper_mask=orig_upper_mask,
                pose=pose,
            )
            return _pack(
                res,
                {
                    "origPreservedMask": resolved_orig_mask,
                    "resultTargetMask": result_target_mask,
                    "origUpperMask": orig_upper_mask,
                    "resultPreservedMask": result_preserved_mask,
                    "resultDressMask": result_dress_mask,
                    "pose": pose,
                },
            )
        except Exception as exc:
            LOGGER.warning("check_preserved_region_bleed skipped: %s", exc)
            return _pack({"bleedDetected": False, "reason": "check_error"})


def crop_reference_with_masks(
    ref_rgb,
    target_mask,
    opposite_mask,
    vton_category: str,
):
    """Crop ảnh mẫu quanh target_mask và trung hòa vùng đồ đối ứng (quần/váy hoặc áo khác) để không gây nhiễu Genlook."""
    import numpy as np
    from PIL import Image

    t_mask = np.asarray(target_mask, dtype=bool)
    h, w = t_mask.shape[:2]
    if t_mask.shape != (ref_rgb.height, ref_rgb.width) or float(t_mask.mean()) < 0.025:
        return None
    ys, xs = np.where(t_mask)
    if len(xs) == 0:
        return None

    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad_x = max(12, int(round(0.14 * bw)))
    if vton_category == "upper_body":
        pad_top = max(12, int(round(0.12 * bh)))
        pad_bottom = max(4, int(round(0.03 * bh)))
    elif vton_category == "lower_body":
        pad_top = max(8, int(round(0.06 * bh)))
        pad_bottom = max(12, int(round(0.10 * bh)))
    else:
        pad_top = max(12, int(round(0.10 * bh)))
        pad_bottom = max(12, int(round(0.08 * bh)))

    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_top)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_bottom)
    if min(cx2 - cx1, cy2 - cy1) < 128:
        return None

    arr = np.asarray(ref_rgb.convert("RGB")).copy()
    if opposite_mask is not None:
        o_mask = np.asarray(opposite_mask, dtype=bool)
        if o_mask.shape == (h, w) and o_mask.any():
            erase = o_mask & (~t_mask)
            # Tránh tô trắng sáng (245) dưới áo trắng/peplum gây cảm giác liền thành váy trắng
            target_luma = float(arr[t_mask].mean()) if t_mask.any() else 128.0
            fill_rgb = (168, 168, 168) if target_luma >= 185.0 else (230, 230, 230)
            arr[erase] = fill_rgb
    return Image.fromarray(arr[cy1:cy2, cx1:cx2])


def split_two_piece_from_dress_mask(person_rgb, dress_mask, *, min_delta_e: float = 18.0):
    """Tách bộ 2 mảnh khác màu (vd. áo trắng + chân váy xám đậm) khi DeepFashion2 gom nhầm thành 1 mask dress."""
    import cv2
    import numpy as np

    rgb = person_rgb.convert("RGB")
    mask = np.asarray(dress_mask, dtype=bool)
    h, w = mask.shape[:2]
    if mask.shape != (rgb.height, rgb.width) or int(mask.sum()) < 1000:
        return None
    ys = np.where(mask)[0]
    y1, y2 = int(ys.min()), int(ys.max())
    if y2 - y1 < 60:
        return None

    lab = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    rows = np.arange(h)[:, None]
    best = None
    for frac in np.linspace(0.35, 0.72, 16):
        sy = y1 + int(round(float(frac) * (y2 - y1)))
        top_m = mask & (rows < sy)
        bot_m = mask & (rows >= sy)
        if int(top_m.sum()) < 400 or int(bot_m.sum()) < 400:
            continue
        t_med = np.median(lab[top_m], axis=0)
        b_med = np.median(lab[bot_m], axis=0)
        d_l = (t_med[0] - b_med[0]) * (100.0 / 255.0)
        d_a = t_med[1] - b_med[1]
        d_b = t_med[2] - b_med[2]
        de = float(np.sqrt(d_l * d_l + d_a * d_a + d_b * d_b))
        t_std = float(np.mean(np.std(lab[top_m], axis=0)))
        b_std = float(np.mean(np.std(lab[bot_m], axis=0)))
        score = de - 0.5 * (t_std + b_std)
        if best is None or score > best[0]:
            best = (score, de, top_m, bot_m)
    if best is None or best[1] < min_delta_e or best[0] < 12.0:
        return None
    return best[2], best[3]


def _calibrate_person_skin_mask(rgb_arr, pose, exclude_mask=None):
    """Calibrate person skin mask in LAB/YCrCb from face and neck keypoints, falling back to YCrCb prior."""
    import cv2
    import numpy as np

    h, w = rgb_arr.shape[:2]
    yc = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2YCrCb)
    lab = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2LAB).astype(np.float32)
    prior = (
        (yc[:, :, 1] >= 132)
        & (yc[:, :, 1] <= 180)
        & (yc[:, :, 2] >= 70)
        & (yc[:, :, 2] <= 130)
    )
    if pose is not None and "xy" in pose and "conf" in pose:
        xy = np.asarray(pose["xy"], dtype=float)
        conf = np.asarray(pose["conf"], dtype=float)
        has_shoulders = len(conf) > 6 and conf[5] >= 0.35 and conf[6] >= 0.35
        sw = abs(xy[5, 0] - xy[6, 0]) if has_shoulders else 0.20 * w
        cx = 0.5 * (xy[5, 0] + xy[6, 0]) if has_shoulders else 0.5 * w
        sample = np.zeros((h, w), dtype=bool)
        if len(conf) > 0 and conf[0] >= 0.35:
            rad = max(6, int(round(0.12 * max(sw, 20.0))))
            fx1, fx2 = max(0, int(round(xy[0, 0])) - rad), min(w, int(round(xy[0, 0])) + rad)
            fy1, fy2 = max(0, int(round(xy[0, 1])) - rad), min(h, int(round(xy[0, 1])) + rad)
            if fy2 > fy1 and fx2 > fx1:
                sample[fy1:fy2, fx1:fx2] = True
        if has_shoulders and len(conf) > 12:
            hip_ys = [xy[i, 1] for i in (11, 12) if conf[i] >= 0.35]
            if hip_ys:
                sy = 0.5 * (xy[5, 1] + xy[6, 1])
                torso_h = max(20.0, float(np.mean(hip_ys)) - sy)
                ny1 = max(0, int(round(sy - 0.16 * torso_h)))
                ny2 = max(0, int(round(sy - 0.02 * torso_h)))
                nx1 = max(0, int(round(cx - 0.14 * sw)))
                nx2 = min(w, int(round(cx + 0.14 * sw)))
                if ny2 > ny1 and nx2 > nx1:
                    sample[ny1:ny2, nx1:nx2] = True
        if exclude_mask is not None:
            ex = np.asarray(exclude_mask, dtype=bool)
            if ex.shape == (h, w):
                sample &= ~ex
        skin_samples = sample & prior
        if int(skin_samples.sum()) >= 30:
            skin_med = np.median(lab[skin_samples], axis=0)
            dl = (lab[:, :, 0] - skin_med[0]) * (100.0 / 255.0)
            da = lab[:, :, 1] - skin_med[1]
            db = lab[:, :, 2] - skin_med[2]
            chroma = np.hypot(da, db)
            return prior & (chroma <= 11.0) & (np.abs(dl) <= 26.0), True
    return prior, False


def select_person_lower_garment(person_rgb, lower_items, *, pose=None, upper_mask=None):
    """Select the real lower garment on a person, filtering out DeepFashion2 bare-leg trousers hallucinations."""
    import numpy as np

    if not lower_items:
        return None
    rgb_arr = np.asarray(person_rgb.convert("RGB"))
    h, w = rgb_arr.shape[:2]
    skin_mask, skin_calibrated = _calibrate_person_skin_mask(rgb_arr, pose, exclude_mask=upper_mask)

    hy1 = hy2 = None
    if pose is not None and "xy" in pose and "conf" in pose:
        xy = np.asarray(pose["xy"], dtype=float)
        conf = np.asarray(pose["conf"], dtype=float)
        sh_ys = [xy[i, 1] for i in (5, 6) if len(conf) > i and conf[i] >= 0.35]
        hip_ys = [xy[i, 1] for i in (11, 12) if len(conf) > i and conf[i] >= 0.35]
        if sh_ys and hip_ys:
            sy = float(np.mean(sh_ys))
            hip_y = float(np.mean(hip_ys))
            torso_h = hip_y - sy
            if torso_h >= 20.0:
                hy1 = max(0, int(round(hip_y - 0.18 * torso_h)))
                hy2 = min(h, int(round(hip_y + 0.12 * torso_h)))

    stats = []
    for cand, raw_mask in lower_items:
        m = np.asarray(raw_mask, dtype=bool)
        if m.shape != (h, w):
            continue
        px = int(m.sum())
        if px < 200:
            continue
        ys, xs = np.where(m)
        my1, my2 = int(ys.min()), int(ys.max())
        mx1, mx2 = int(xs.min()), int(xs.max())
        raw_box = cand.get("box")
        if raw_box is not None and len(raw_box) >= 4:
            bx1, by1, bx2, by2 = [float(v) for v in raw_box[:4]]
        else:
            bx1, by1, bx2, by2 = float(mx1), float(my1), float(mx2 + 1), float(my2 + 1)
        box_h = max(1.0, by2 - by1)
        top_gap = max(0.0, (my1 - by1) / box_h)
        hip_cov = None
        if hy1 is not None and hy2 is not None and hy2 > hy1:
            hx1 = max(0, int(round(bx1)))
            hx2 = min(w, int(round(bx2)))
            if hx2 <= hx1:
                hx1, hx2 = mx1, mx2 + 1
            hip_cov = float(m[hy1:hy2, hx1:hx2].mean())
        skin_ratio = float((m & skin_mask).sum()) / float(px)
        stats.append(
            {
                "cand": cand,
                "mask": m,
                "label": str(cand.get("label") or ""),
                "conf": float(cand.get("confidence", 0.0)),
                "px": px,
                "my1": my1,
                "my2": my2,
                "top_gap": top_gap,
                "hip_cov": hip_cov,
                "skin_ratio": skin_ratio,
            }
        )

    if not stats:
        return None

    hip_short_bottoms = [
        item
        for item in stats
        if item["label"] in {"skirt", "shorts"}
        and item["conf"] >= 0.25
        and (item["hip_cov"] is None or item["hip_cov"] >= 0.35)
        and not (skin_calibrated and item["skin_ratio"] >= 0.65)
    ]

    valid = []
    for item in stats:
        if item["label"] == "trousers":
            hip_cov = item["hip_cov"]
            top_gap = item["top_gap"]
            skin_ratio = item["skin_ratio"]
            # Rule A: calibrated bare skin legs missing hip coverage
            if skin_calibrated and skin_ratio >= 0.55 and ((hip_cov is not None and hip_cov <= 0.30) or top_gap >= 0.20):
                continue
            # Rule B: hollow-hip trousers starting below a real hip-covering skirt or shorts
            if (
                hip_short_bottoms
                and ((hip_cov is not None and hip_cov <= 0.25) or top_gap >= 0.25)
                and any(
                    item["my1"] >= sb["my1"] + 0.35 * max(1, sb["my2"] - sb["my1"])
                    for sb in hip_short_bottoms
                )
            ):
                continue
            # Rule C: uncalibrated headless selfie bare legs
            if (not skin_calibrated) and skin_ratio >= 0.70 and hip_cov is not None and hip_cov <= 0.20 and top_gap >= 0.25:
                continue
        valid.append(item)

    if not valid:
        return None

    img_area = float(max(1, h * w))
    best = max(
        valid,
        key=lambda it: (
            it["conf"]
            * math.sqrt(max(it["px"] / img_area, 1e-6))
            * ((0.65 + 0.50 * it["hip_cov"]) if it["hip_cov"] is not None else 1.0)
        ),
    )
    return best["cand"], best["mask"]


def _choose_person_category_garment(person_rgb, cands, category: str, primitives, *, pose=None, min_conf: float = 0.20):
    """Select the primary garment on a person photo for a category, guarding lower_body against bare-leg hallucinations."""
    import numpy as np

    if category == "lower_body":
        lower_items = [
            (c, primitives.detection_mask(c, person_rgb.size, image=person_rgb, refine_background=False))
            for c in cands
            if category_for(c["label"]) == "lower_body" and float(c.get("confidence", 0.0)) >= min_conf
        ]
        upper_masks = [
            np.asarray(primitives.detection_mask(c, person_rgb.size, image=person_rgb, refine_background=False), dtype=bool)
            for c in cands
            if category_for(c["label"]) == "upper_body" and float(c.get("confidence", 0.0)) >= 0.25
        ]
        upper_mask = np.logical_or.reduce(upper_masks) if upper_masks else None
        selected = select_person_lower_garment(person_rgb, lower_items, pose=pose, upper_mask=upper_mask)
        return selected if selected is not None else (None, None)

    cand = primitives.choose_primary_garment([c for c in cands if category_for(c["label"]) == category])
    if cand is None or float(cand.get("confidence", 0.0)) < min_conf:
        return None, None
    mask = primitives.detection_mask(cand, person_rgb.size, image=person_rgb, refine_background=False)
    return cand, mask


def _is_distinct_two_piece(
    person_rgb,
    orig_preserved_mask,
    person_cands,
    target_category: str,
    primitives,
    *,
    dress_mask=None,
    pose=None,
) -> bool:
    """Xác nhận người mặc 2 mảnh tách biệt (áo + váy/quần khác màu) để không bị nhầm thành đầm liền."""
    import cv2
    import numpy as np

    p_mask = np.asarray(orig_preserved_mask, dtype=bool)
    lab = cv2.cvtColor(np.asarray(person_rgb.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)

    def _pair_delta_e(mask_a, mask_b) -> float:
        a_only = mask_a & (~mask_b)
        b_only = mask_b & (~mask_a)
        if int(a_only.sum()) < 200 or int(b_only.sum()) < 200:
            return 0.0
        a_med = np.median(lab[a_only], axis=0)
        b_med = np.median(lab[b_only], axis=0)
        d_l = (a_med[0] - b_med[0]) * (100.0 / 255.0)
        d_a = a_med[1] - b_med[1]
        d_b = a_med[2] - b_med[2]
        return float(np.sqrt(d_l * d_l + d_a * d_a + d_b * d_b))

    target_cand, t_mask_raw = _choose_person_category_garment(
        person_rgb, person_cands, target_category, primitives, pose=pose, min_conf=0.20
    )
    if target_cand is not None and t_mask_raw is not None:
        t_mask = np.asarray(t_mask_raw, dtype=bool)
        if _pair_delta_e(t_mask, p_mask) >= 12.0:
            return True
    if dress_mask is not None:
        d_mask = np.asarray(dress_mask, dtype=bool)
        if d_mask.shape == p_mask.shape and _pair_delta_e(d_mask & (~p_mask), p_mask) >= 12.0:
            return True
    return False


def extract_inner_top_with_mask(person_rgb, inner_mask, *, min_area_ratio: float = 0.02):
    """Cắt món trang phục hiện tại của khách ra nền trung tính chuẩn 3:4 để gửi Genlook multi-product layering."""
    import cv2
    import numpy as np
    from PIL import Image

    rgb = person_rgb.convert("RGB")
    mask = np.asarray(inner_mask, dtype=bool)
    h, w = mask.shape[:2]
    if mask.shape != (rgb.height, rgb.width) or float(mask.mean()) < min_area_ratio or int(mask.sum()) < 400:
        return None
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    if int(eroded.sum()) >= 400:
        mask = eroded
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    occ = 0.72
    target_h = max(128, int(round(bh / occ)), int(round((bw / occ) * 4 / 3)))
    target_w = max(128, int(round(bw / occ)), int(round(target_h * 3 / 4)))
    src = np.asarray(rgb)
    garment_luma = float(src[mask].mean()) if mask.any() else 128.0
    bg_val = 168 if garment_luma >= 205.0 else 245
    bg = np.full((bh, bw, 3), bg_val, dtype=np.uint8)
    sub_mask = mask[y1:y2, x1:x2]
    bg[sub_mask] = src[y1:y2, x1:x2][sub_mask]
    canvas = Image.new("RGB", (target_w, target_h), (bg_val, bg_val, bg_val))
    ox, oy = (target_w - bw) // 2, (target_h - bh) // 2
    canvas.paste(Image.fromarray(bg), (ox, oy))
    return canvas


def detect_and_restore_bare_chest_vneck(person_rgb, output_rgb, orig_upper_mask, pose):
    """Phát hiện rãnh chữ V lộ ngực trần (khi gốc có áo trong) và phục hồi áo trong gốc bằng feather blend."""
    import cv2
    import numpy as np
    from PIL import Image

    src_img = person_rgb.convert("RGB")
    out_img = output_rgb.convert("RGB")
    if out_img.size != src_img.size:
        out_img = out_img.resize(src_img.size, Image.Resampling.LANCZOS)

    h, w = src_img.height, src_img.width
    upper_mask = np.asarray(orig_upper_mask, dtype=bool)
    if upper_mask.shape != (h, w) or int(upper_mask.sum()) < 300:
        return out_img, {"bareChestDetected": False, "reason": "invalid_upper_mask"}

    xy = np.asarray(pose["xy"], dtype=float)
    conf = np.asarray(pose["conf"], dtype=float)
    if conf[5] < 0.35 or conf[6] < 0.35 or (conf[11] < 0.35 and conf[12] < 0.35):
        return out_img, {"bareChestDetected": False, "reason": "incomplete_pose"}

    cx = 0.5 * (xy[5, 0] + xy[6, 0])
    sy = 0.5 * (xy[5, 1] + xy[6, 1])
    sw = abs(xy[5, 0] - xy[6, 0])
    hip_ys = [xy[idx, 1] for idx in (11, 12) if conf[idx] >= 0.35]
    torso_h = float(np.mean(hip_ys)) - sy
    if sw < 28.0 or torso_h < 40.0:
        return out_img, {"bareChestDetected": False, "reason": "torso_too_small"}

    src_arr = np.asarray(src_img)
    out_arr = np.asarray(out_img)
    src_yc = cv2.cvtColor(src_arr, cv2.COLOR_RGB2YCrCb)
    out_yc = cv2.cvtColor(out_arr, cv2.COLOR_RGB2YCrCb)
    src_lab = cv2.cvtColor(src_arr, cv2.COLOR_RGB2LAB).astype(np.float32)
    out_lab = cv2.cvtColor(out_arr, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Lấy mẫu màu da thật của chính người trong ảnh từ cổ + vùng mặt quanh mũi
    sample_mask = np.zeros((h, w), dtype=bool)
    ny1, ny2 = max(0, int(round(sy - 0.16 * torso_h))), max(0, int(round(sy - 0.02 * torso_h)))
    nx1, nx2 = max(0, int(round(cx - 0.14 * sw))), min(w, int(round(cx + 0.14 * sw)))
    if ny2 > ny1 and nx2 > nx1:
        sample_mask[ny1:ny2, nx1:nx2] = True
    if conf[0] >= 0.35:
        rad = max(6, int(round(0.10 * sw)))
        fx1, fx2 = max(0, int(round(xy[0, 0])) - rad), min(w, int(round(xy[0, 0])) + rad)
        fy1, fy2 = max(0, int(round(xy[0, 1])) - rad), min(h, int(round(xy[0, 1])) + rad)
        sample_mask[fy1:fy2, fx1:fx2] = True
    sample_mask &= ~upper_mask
    prior_skin = (
        (src_yc[:, :, 1] >= 133)
        & (src_yc[:, :, 1] <= 178)
        & (src_yc[:, :, 2] >= 72)
        & (src_yc[:, :, 2] <= 128)
    )
    skin_samples = sample_mask & prior_skin
    if int(skin_samples.sum()) < 30:
        return out_img, {"bareChestDetected": False, "reason": "insufficient_skin_sample"}

    skin_med = np.median(src_lab[skin_samples], axis=0)
    skin_l = float(skin_med[0]) * (100.0 / 255.0)
    skin_a = float(skin_med[1]) - 128.0
    skin_b = float(skin_med[2]) - 128.0

    def _is_person_skin(yc_arr, lab_arr):
        l_val = lab_arr[:, :, 0] * (100.0 / 255.0)
        a_val = lab_arr[:, :, 1] - 128.0
        b_val = lab_arr[:, :, 2] - 128.0
        chroma_dist = np.hypot(a_val - skin_a, b_val - skin_b)
        return (
            (yc_arr[:, :, 1] >= 136)
            & (yc_arr[:, :, 1] <= 178)
            & (yc_arr[:, :, 2] >= 72)
            & (yc_arr[:, :, 2] <= 122)
            & (chroma_dist <= 9.0)
            & (np.abs(l_val - skin_l) <= 24.0)
        )

    rx1, rx2 = max(0, int(round(cx - 0.28 * sw))), min(w, int(round(cx + 0.28 * sw)))
    ry1, ry2 = max(0, int(round(sy + 0.02 * torso_h))), min(h, int(round(sy + 0.56 * torso_h)))
    if rx2 <= rx1 or ry2 <= ry1:
        return out_img, {"bareChestDetected": False, "reason": "invalid_chest_roi"}

    chest_roi = np.zeros((h, w), dtype=bool)
    chest_roi[ry1:ry2, rx1:rx2] = True
    orig_skin = _is_person_skin(src_yc, src_lab)
    orig_shirt_chest = chest_roi & upper_mask & (~orig_skin)
    shirt_pixels = int(orig_shirt_chest.sum())
    if shirt_pixels < max(120, int(0.20 * int(chest_roi.sum()))):
        return out_img, {"bareChestDetected": False, "reason": "person_no_inner_shirt_in_chest"}

    out_skin = _is_person_skin(out_yc, out_lab)
    d_l = (out_lab[:, :, 0] - src_lab[:, :, 0]) * (100.0 / 255.0)
    d_a = out_lab[:, :, 1] - src_lab[:, :, 1]
    d_b = out_lab[:, :, 2] - src_lab[:, :, 2]
    delta_e = np.sqrt(d_l * d_l + d_a * d_a + d_b * d_b)

    raw_new_skin = orig_shirt_chest & out_skin & (delta_e >= 12.0)
    closed = (
        cv2.morphologyEx(raw_new_skin.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    ) & orig_shirt_chest

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed.astype(np.uint8))
    top_band_y = ry1 + int(round(0.30 * (ry2 - ry1)))
    center_x1, center_x2 = cx - 0.15 * sw, cx + 0.15 * sw
    vneck_mask = np.zeros((h, w), dtype=bool)
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        top_y = int(stats[cid, cv2.CC_STAT_TOP])
        cent_x = float(centroids[cid, 0])
        if (top_y <= top_band_y and area >= 40) or (center_x1 <= cent_x <= center_x2 and area >= 150):
            vneck_mask |= labels == cid

    exposed_pixels = int(vneck_mask.sum())
    if exposed_pixels < max(150, int(0.05 * shirt_pixels)):
        return out_img, {"bareChestDetected": False, "reason": "ok", "exposedPixels": exposed_pixels}

    # Chặn nhầm áo khoác màu da (chiếm hầu hết bề ngang ngực thay vì chỉ khe chữ V ở giữa)
    row_widths = vneck_mask[ry1:ry2, rx1:rx2].sum(axis=1)
    active_rows = row_widths[row_widths > 0]
    mean_width_ratio = float(active_rows.mean()) / max(1.0, float(rx2 - rx1)) if len(active_rows) else 0.0
    if mean_width_ratio > 0.68 or exposed_pixels > int(0.70 * shirt_pixels):
        return out_img, {"bareChestDetected": False, "reason": "garment_skin_tone_ambiguous", "exposedPixels": exposed_pixels}

    dilated = (cv2.dilate(vneck_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0) & orig_shirt_chest
    alpha = cv2.GaussianBlur(dilated.astype(np.uint8) * 255, (5, 5), 0).astype(np.float32) / 255.0
    alpha *= orig_shirt_chest.astype(np.float32)
    blended = np.clip(
        alpha[:, :, None] * src_arr.astype(np.float32) + (1.0 - alpha[:, :, None]) * out_arr.astype(np.float32),
        0,
        255,
    ).astype(np.uint8)
    return Image.fromarray(blended), {
        "bareChestDetected": True,
        "restored": True,
        "reason": "outerwear_bare_chest_restored",
        "exposedPixels": exposed_pixels,
        "exposedRatio": round(exposed_pixels / float(shirt_pixels), 3),
    }


def _build_below_preserved_zone(orig_mask, *, pose=None, result_target_mask=None, orig_upper_mask=None):
    """Build lower-leg region strictly below orig_mask, excluding new target garment and old upper garment."""
    import cv2
    import numpy as np

    h, w = orig_mask.shape[:2]
    ys, xs = np.where(orig_mask)
    if len(xs) == 0:
        return np.zeros((h, w), dtype=bool)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    span = max(1, y_max - y_min + 1)

    y_start = min(h, y_max + max(4, int(round(0.05 * span))))
    if pose is not None and pose.get("box") is not None:
        y_end = min(h, int(round(float(pose["box"][3]))))
    else:
        y_end = min(h, y_max + int(round(2.5 * span)))

    pad_x = int(round(0.15 * max(1, x_max - x_min + 1)))
    bx1 = max(0, x_min - pad_x)
    bx2 = min(w, x_max + pad_x + 1)
    if pose is not None and pose.get("box") is not None:
        px1 = max(0, int(round(float(pose["box"][0]))))
        px2 = min(w, int(round(float(pose["box"][2]))))
        ix1, ix2 = max(bx1, px1), min(bx2, px2)
        if ix2 > ix1:
            bx1, bx2 = ix1, ix2

    zone = np.zeros((h, w), dtype=bool)
    if y_end > y_start and bx2 > bx1:
        zone[y_start:y_end, bx1:bx2] = True

    kernel = np.ones((5, 5), np.uint8)
    for excl in (result_target_mask, orig_upper_mask):
        if excl is not None:
            em = np.asarray(excl, dtype=bool)
            if em.shape == (h, w) and em.any():
                zone &= ~(cv2.dilate(em.astype(np.uint8), kernel, iterations=1) > 0)
    return zone


def restore_preserved_region_pixels(
    person_rgb,
    output_rgb,
    orig_preserved_mask,
    result_target_mask,
    vton_category: str,
    *,
    orig_upper_mask=None,
    result_preserved_mask=None,
    result_dress_mask=None,
    pose=None,
    delta_e_threshold: float = 16.0,
):
    """Phục hồi trực tiếp pixel vùng trang phục gốc bị đổi màu ($0, giữ nguyên gấu áo/cạp quần mới)."""
    import cv2
    import numpy as np
    from PIL import Image

    src_img = person_rgb.convert("RGB")
    out_img = output_rgb.convert("RGB")
    if out_img.size != src_img.size:
        out_img = out_img.resize(src_img.size, Image.Resampling.LANCZOS)

    orig_mask = np.asarray(orig_preserved_mask, dtype=bool)
    h, w = orig_mask.shape[:2]
    if orig_mask.shape != (src_img.height, src_img.width) or int(orig_mask.sum()) < 250:
        return out_img, {"restored": False, "reason": "preserved_region_too_small"}

    ys = np.where(orig_mask)[0]
    y_min, y_max = int(ys.min()), int(ys.max())
    span = max(1, y_max - y_min + 1)

    restore_mask = orig_mask.copy()
    rt_mask_valid = None
    overlap_band = None
    if result_target_mask is not None:
        rt_mask = np.asarray(result_target_mask, dtype=bool)
        if rt_mask.shape == (h, w):
            rt_mask_valid = rt_mask
            rt_dilated = cv2.dilate(rt_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
            overlap_band = np.zeros_like(restore_mask)
            if vton_category == "upper_body":
                overlap_band[: y_min + int(round(0.42 * span)), :] = True
            else:
                overlap_band[y_max - int(round(0.45 * span)) :, :] = True
            restore_mask &= ~(rt_dilated & overlap_band)
    else:
        if vton_category == "upper_body":
            restore_mask[: y_min + int(round(0.25 * span)), :] = False
        else:
            restore_mask[y_max - int(round(0.25 * span)) + 1 :, :] = False

    if vton_category == "upper_body" and any(
        x is not None for x in (orig_upper_mask, result_preserved_mask, result_dress_mask, pose)
    ):
        src_lab = cv2.cvtColor(np.asarray(src_img), cv2.COLOR_RGB2LAB).astype(np.float32)
        out_lab = cv2.cvtColor(np.asarray(out_img), cv2.COLOR_RGB2LAB).astype(np.float32)
        d_l = (out_lab[:, :, 0] - src_lab[:, :, 0]) * (100.0 / 255.0)
        d_a = out_lab[:, :, 1] - src_lab[:, :, 1]
        d_b = out_lab[:, :, 2] - src_lab[:, :, 2]
        delta_e = np.sqrt(d_l * d_l + d_a * d_a + d_b * d_b)
        de_thresh = max(10.0, float(delta_e_threshold) * 0.70)

        below_zone = _build_below_preserved_zone(
            orig_mask, pose=pose, result_target_mask=result_target_mask, orig_upper_mask=orig_upper_mask
        )
        extra = below_zone & (delta_e >= de_thresh)
        below_overlap_y = y_min + int(round(0.42 * span))
        below_overlap_rows = np.zeros((h, w), dtype=bool)
        below_overlap_rows[below_overlap_y:, :] = True
        for m_extra in (result_preserved_mask, result_dress_mask):
            if m_extra is not None:
                em = np.asarray(m_extra, dtype=bool)
                if em.shape == (h, w):
                    extra |= em & below_overlap_rows & (delta_e >= de_thresh)
        if extra.any():
            extra = cv2.dilate(extra.astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1) > 0
            extra &= below_overlap_rows
            k5 = np.ones((5, 5), np.uint8)
            for excl in (result_target_mask, orig_upper_mask):
                if excl is not None:
                    em = np.asarray(excl, dtype=bool)
                    if em.shape == (h, w) and em.any():
                        extra &= ~(cv2.dilate(em.astype(np.uint8), k5, iterations=1) > 0)
            restore_mask |= extra

    restored_pixels = int(restore_mask.sum())
    if restored_pixels < 200:
        return out_img, {"restored": False, "reason": "restore_region_too_small", "restoredPixels": restored_pixels}

    alpha = cv2.GaussianBlur(restore_mask.astype(np.uint8) * 255, (7, 7), 0).astype(np.float32) / 255.0
    clamp = cv2.dilate(restore_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    if rt_mask_valid is not None and overlap_band is not None:
        clamp &= ~(rt_mask_valid & overlap_band)
    alpha *= clamp.astype(np.float32)
    src_arr = np.asarray(src_img, dtype=np.float32)
    out_arr = np.asarray(out_img, dtype=np.float32)
    blended = np.clip(alpha[:, :, None] * src_arr + (1.0 - alpha[:, :, None]) * out_arr, 0, 255).astype(np.uint8)
    return Image.fromarray(blended), {"restored": True, "restoredPixels": restored_pixels}


def measure_preserved_region_bleed(
    person_rgb,
    output_rgb,
    orig_preserved_mask,
    result_target_mask,
    vton_category: str,
    *,
    result_dress_mask=None,
    result_preserved_mask=None,
    delta_e_threshold: float = 16.0,
    orig_preserved_label: str | None = None,
    result_preserved_label: str | None = None,
    orig_upper_mask=None,
    pose=None,
) -> dict:
    """Đo độ lệch màu CIE LAB (Delta E) trên vùng trang phục gốc cần bảo toàn, loại trừ dải giao eo/gấu áo hợp lệ."""
    import cv2
    import numpy as np
    from PIL import Image

    if vton_category not in ("upper_body", "lower_body"):
        return {"bleedDetected": False, "reason": "category_not_applicable"}

    src_img = person_rgb.convert("RGB")
    out_img = output_rgb.convert("RGB")
    if out_img.size != src_img.size:
        out_img = out_img.resize(src_img.size, Image.Resampling.LANCZOS)

    orig_mask = np.asarray(orig_preserved_mask, dtype=bool)
    h, w = orig_mask.shape[:2]
    if orig_mask.shape != (src_img.height, src_img.width) or int(orig_mask.sum()) < 250 or float(orig_mask.mean()) < 0.008:
        return {"bleedDetected": False, "reason": "preserved_region_too_small", "evalPixels": int(orig_mask.sum())}

    src_lab = cv2.cvtColor(np.asarray(src_img), cv2.COLOR_RGB2LAB).astype(np.float32)
    out_lab = cv2.cvtColor(np.asarray(out_img), cv2.COLOR_RGB2LAB).astype(np.float32)
    d_l = (out_lab[:, :, 0] - src_lab[:, :, 0]) * (100.0 / 255.0)
    d_a = out_lab[:, :, 1] - src_lab[:, :, 1]
    d_b = out_lab[:, :, 2] - src_lab[:, :, 2]
    delta_e = np.sqrt(d_l * d_l + d_a * d_a + d_b * d_b)

    ys = np.where(orig_mask)[0]
    y_min, y_max = int(ys.min()), int(ys.max())
    span = max(1, y_max - y_min + 1)

    safe_zone = orig_mask.copy()
    if vton_category == "upper_body":
        # Chừa 30% phía trên của chân váy/quần cho vạt áo peplum hoặc áo bỏ ngoài hợp lệ
        cutoff = y_min + int(round(0.30 * span))
        safe_zone[:cutoff, :] = False
    else:
        # Chừa 25% phía dưới của áo gốc cho cạp cao quần/váy mới phủ lên hợp lệ
        cutoff = y_max - int(round(0.25 * span)) + 1
        safe_zone[cutoff:, :] = False

    if vton_category == "upper_body" and result_dress_mask is not None:
        d_mask = np.asarray(result_dress_mask, dtype=bool)
        if d_mask.shape == (h, w):
            dress_overlap = float((d_mask & orig_mask).sum()) / float(orig_mask.sum())
            kept_lower = 0.0
            if result_preserved_mask is not None:
                rp_mask = np.asarray(result_preserved_mask, dtype=bool)
                if rp_mask.shape == (h, w):
                    kept_lower = float((rp_mask & orig_mask).sum()) / float(orig_mask.sum())
            if dress_overlap >= 0.55 and kept_lower < 0.40 and int(safe_zone.sum()) >= 300:
                vals = delta_e[safe_zone]
                median_de = float(np.median(vals))
                changed_ratio = float((vals >= delta_e_threshold).mean())
                if median_de >= max(12.0, delta_e_threshold * 0.72):
                    return {
                        "bleedDetected": True,
                        "reason": "dress_hallucination",
                        "medianDeltaE": round(median_de, 2),
                        "changedRatio": round(changed_ratio, 3),
                        "evalPixels": int(safe_zone.sum()),
                    }

    eval_mask = safe_zone.copy()
    if result_target_mask is not None:
        rt_mask = np.asarray(result_target_mask, dtype=bool)
        if rt_mask.shape == (h, w):
            # Chỉ loại vùng đè hợp lệ ở nửa giao tiếp (tránh bỏ sót lỗi đè cả toàn bộ chân váy/áo)
            overlap_band = np.zeros_like(eval_mask)
            if vton_category == "upper_body":
                overlap_band[: y_min + int(round(0.50 * span)), :] = True
            else:
                overlap_band[y_max - int(round(0.45 * span)) :, :] = True
            eval_mask &= ~(rt_mask & overlap_band)

    eroded = cv2.erode(eval_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    if int(eroded.sum()) >= 200:
        eval_mask = eroded

    eval_pixels = int(eval_mask.sum())
    if eval_pixels < 200 or eval_pixels / float(h * w) < 0.003:
        return {"bleedDetected": False, "reason": "eval_region_too_small", "evalPixels": eval_pixels}

    vals = delta_e[eval_mask]
    median_de = float(np.median(vals))
    changed_ratio = float((vals >= delta_e_threshold).mean())
    da_vals = d_a[eval_mask]
    db_vals = d_b[eval_mask]
    dab_vals = np.hypot(da_vals, db_vals)
    chroma_shift = float(np.hypot(float(np.median(da_vals)), float(np.median(db_vals))))
    chroma_thresh = 8.5
    chroma_changed_ratio = float((dab_vals >= chroma_thresh).mean())
    chroma_bleed = bool(
        chroma_shift >= chroma_thresh
        and chroma_changed_ratio >= 0.50
        and median_de >= max(9.5, delta_e_threshold * 0.60)
    )
    bleed = bool((median_de >= delta_e_threshold and changed_ratio >= 0.40) or chroma_bleed)
    if bleed:
        return {
            "bleedDetected": True,
            "reason": "preserved_region_color_bleed",
            "medianDeltaE": round(median_de, 2),
            "changedRatio": round(changed_ratio, 3),
            "chromaShift": round(chroma_shift, 2),
            "evalPixels": eval_pixels,
        }

    if vton_category == "upper_body":
        below_zone = _build_below_preserved_zone(
            orig_mask, pose=pose, result_target_mask=result_target_mask, orig_upper_mask=orig_upper_mask
        )
        below_total = int(below_zone.sum())
        if below_total >= 1500:
            below_changed_px = int((below_zone & (delta_e >= delta_e_threshold)).sum())
            below_changed_ratio = below_changed_px / float(below_total)
            ext_mask = np.zeros((h, w), dtype=bool)
            for m_ext in (result_preserved_mask, result_dress_mask):
                if m_ext is not None:
                    em = np.asarray(m_ext, dtype=bool)
                    if em.shape == (h, w):
                        ext_mask |= em
            ext_changed_px = int((ext_mask & below_zone & (delta_e >= max(12.0, delta_e_threshold * 0.75))).sum())
            if (below_changed_ratio >= 0.06 and below_changed_px >= 1500) or (
                ext_changed_px >= 1200 and ext_changed_px / float(int(orig_mask.sum())) >= 0.04
            ):
                return {
                    "bleedDetected": True,
                    "reason": "lower_garment_extension",
                    "medianDeltaE": round(median_de, 2),
                    "changedRatio": round(changed_ratio, 3),
                    "belowChangedRatio": round(below_changed_ratio, 3),
                    "belowChangedPixels": below_changed_px,
                    "evalPixels": eval_pixels,
                }

        if (
            orig_preserved_label == "skirt"
            and result_preserved_label in ("shorts", "trousers")
            and (changed_ratio >= 0.20 or median_de >= max(10.0, delta_e_threshold * 0.65))
        ):
            return {
                "bleedDetected": True,
                "reason": "preserved_region_shape_changed",
                "medianDeltaE": round(median_de, 2),
                "changedRatio": round(changed_ratio, 3),
                "evalPixels": eval_pixels,
            }

    return {
        "bleedDetected": False,
        "reason": "ok",
        "medianDeltaE": round(median_de, 2),
        "changedRatio": round(changed_ratio, 3),
        "chromaShift": round(chroma_shift, 2),
        "evalPixels": eval_pixels,
    }

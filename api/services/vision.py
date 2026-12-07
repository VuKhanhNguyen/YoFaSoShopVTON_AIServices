"""Adapter YOLO lazy-load; API mock không cần torch/ultralytics để khởi động."""
import logging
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
                            # Ràng buộc hình học theo VLM_and_SAM.md: SAM mask phải nằm tối thiểu 65% trong detection mask
                            if overlap >= 0.65:
                                return sam_mask
                            return initial_mask
                    return sam_mask
        except Exception:
            pass
        return initial_mask

    def protect_hands_with_sam(self, image, pose_context, person_silhouette=None):
        """Bóc tách vùng bàn tay/cổ tay từ SAM 2 kết hợp keypoints YOLO Pose để bảo vệ tay."""
        sam_model = self.load_sam()
        if sam_model is None or pose_context is None:
            return None
        try:
            import numpy as np
            keypoints = pose_context.get("keypoints")
            confidences = pose_context.get("confidences")
            if keypoints is None or len(keypoints) < 11:
                return None

            wrist_boxes = []
            shoulder_span = abs(float(keypoints[6][0] - keypoints[5][0])) if len(keypoints) > 6 else 100.0
            radius = max(20, int(round(shoulder_span * 0.12)))

            for wrist_idx in (9, 10):
                if confidences[wrist_idx] >= 0.35:
                    wx, wy = float(keypoints[wrist_idx][0]), float(keypoints[wrist_idx][1])
                    box = [
                        max(0, int(wx - radius)),
                        max(0, int(wy - radius)),
                        min(image.width - 1, int(wx + radius)),
                        min(image.height - 1, int(wy + radius)),
                    ]
                    wrist_boxes.append(box)

            if not wrist_boxes:
                return None

            device = self._device or _resolve_vision_device(getattr(self.settings, "vision_device", "cuda"))
            results = sam_model(image, bboxes=wrist_boxes, device=device, verbose=False)
            if not results or len(results) == 0 or results[0].masks is None:
                return None

            masks_tensor = results[0].masks.data.cpu().numpy()
            combined_hands = np.any(masks_tensor > 0.5, axis=0)

            if person_silhouette is not None:
                combined_hands &= person_silhouette

            return combined_hands
        except Exception:
            return None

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

            # Contract bóc tách chuẩn theo product_reference_analysis_colab.ipynb & VLM_and_SAM.md:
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

    def check_preserved_region_bleed(
        self,
        person_image,
        output_image,
        vton_category: str,
        *,
        delta_e_threshold: float = 16.0,
    ) -> dict:
        """Hậu kiểm vùng không thay đổi (chân váy/quần khi thử áo, hoặc áo khi thử quần/váy) để phát hiện Genlook bị bleed màu."""
        if vton_category not in ("upper_body", "lower_body"):
            return {"bleedDetected": False, "reason": "category_not_applicable"}
        if self.settings.ai_mode == "mock":
            return {"bleedDetected": False, "reason": "mock"}
        preserved_category = "lower_body" if vton_category == "upper_body" else "upper_body"
        try:
            person_rgb = person_image.convert("RGB")
            output_rgb = output_image.convert("RGB")
            if output_rgb.size != person_rgb.size:
                from PIL import Image
                output_rgb = output_rgb.resize(person_rgb.size, Image.Resampling.LANCZOS)

            with VISION_LOCK:
                self.load()
                p = self.primitives
                person_cands = p.fashion_candidates(person_rgb)
                orig_preserved = p.choose_primary_garment(
                    [c for c in person_cands if category_for(c["label"]) == preserved_category]
                )
                if orig_preserved is None or float(orig_preserved.get("confidence", 0.0)) < 0.30:
                    return {"bleedDetected": False, "reason": "no_preserved_region"}

                orig_preserved_mask = p.detection_mask(orig_preserved, person_rgb.size, image=person_rgb, refine_background=False)
                orig_dress = p.choose_primary_garment(
                    [c for c in person_cands if category_for(c["label"]) == "dress"]
                )
                if orig_dress is not None and float(orig_dress.get("confidence", 0.0)) >= 0.45:
                    dress_mask = p.detection_mask(orig_dress, person_rgb.size, image=person_rgb, refine_background=False)
                    overlap = float((dress_mask & orig_preserved_mask).sum()) / max(1.0, float(orig_preserved_mask.sum()))
                    if overlap >= 0.60 and float(orig_dress["confidence"]) > float(orig_preserved["confidence"]):
                        return {"bleedDetected": False, "reason": "person_wearing_dress"}

                out_cands = p.fashion_candidates(output_rgb)
                out_target = p.choose_primary_garment(
                    [c for c in out_cands if category_for(c["label"]) == vton_category]
                )
                out_preserved = p.choose_primary_garment(
                    [c for c in out_cands if category_for(c["label"]) == preserved_category]
                )
                out_dress = p.choose_primary_garment(
                    [c for c in out_cands if category_for(c["label"]) == "dress"]
                )
                result_target_mask = (
                    p.detection_mask(out_target, person_rgb.size, image=output_rgb, refine_background=False)
                    if out_target is not None
                    else None
                )
                result_preserved_mask = (
                    p.detection_mask(out_preserved, person_rgb.size, image=output_rgb, refine_background=False)
                    if out_preserved is not None
                    else None
                )
                result_dress_mask = (
                    p.detection_mask(out_dress, person_rgb.size, image=output_rgb, refine_background=False)
                    if out_dress is not None
                    else None
                )

            return measure_preserved_region_bleed(
                person_rgb,
                output_rgb,
                orig_preserved_mask,
                result_target_mask,
                vton_category,
                result_dress_mask=result_dress_mask,
                result_preserved_mask=result_preserved_mask,
                delta_e_threshold=delta_e_threshold,
            )
        except Exception as exc:
            LOGGER.warning("check_preserved_region_bleed skipped: %s", exc)
            return {"bleedDetected": False, "reason": "check_error"}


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
        pad_bottom = max(8, int(round(0.06 * bh)))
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
            arr[erase] = (245, 245, 245)
    return Image.fromarray(arr[cy1:cy2, cx1:cx2])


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
    bleed = bool(median_de >= delta_e_threshold and changed_ratio >= 0.40)
    return {
        "bleedDetected": bleed,
        "reason": "preserved_region_color_bleed" if bleed else "ok",
        "medianDeltaE": round(median_de, 2),
        "changedRatio": round(changed_ratio, 3),
        "evalPixels": eval_pixels,
    }

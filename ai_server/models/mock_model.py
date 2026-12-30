"""Mock model dùng để phát triển và kiểm thử tích hợp BE <-> AI khi không có GPU/trọng số."""

from __future__ import annotations

import hashlib
from typing import Any, List

from ai_server.models.base import (
    BaseICHModel,
    CaseInferenceOutput,
    ModelError,
    SliceInput,
    SliceOutput,
    build_case_summary_and_flags,
)
from ai_server.models.registry import register_model


@register_model("mock")
class MockICHModel(BaseICHModel):
    """Giả lập kết quả suy luận hợp lệ (không dùng cho chẩn đoán thật)."""

    supports_gradcam = False

    def load(self, weights_path: str, device: str = "auto", **kwargs: Any) -> None:
        self.version = "mock-1.0.0"
        self.device_str = "cpu"
        self.gpu_name = None
        self.recommended_thresholds = {
            "epidural": 0.45,
            "intraparenchymal": 0.50,
            "intraventricular": 0.50,
            "subarachnoid": 0.45,
            "subdural": 0.45,
            "any": 0.50,
        }
        self.is_loaded = True

    def predict_case(
        self,
        slices: List[SliceInput],
        include_preview: bool = False,
        include_heatmap: bool = False,
    ) -> CaseInferenceOutput:
        if not slices:
            raise ModelError(
                code="EMPTY_IMAGES",
                message="Danh sách ảnh đầu vào trống",
                http_status=400,
            )

        outputs: List[SliceOutput] = []
        for idx, sl in enumerate(slices):
            # Giả lập kiểm tra lỗi DICOM hỏng nếu file rỗng hoặc bắt đầu bằng b"CORRUPT"
            if len(sl.raw_bytes) < 4 or sl.raw_bytes.startswith(b"CORRUPT"):
                raise ModelError(
                    code="SLICE_UNREADABLE",
                    message="Không đọc được file DICOM",
                    scan_image_id=sl.scan_image_id,
                    http_status=422,
                )

            digest = hashlib.sha256(sl.raw_bytes).digest()
            sub_probs = {
                cls_name: round((digest[i] / 255.0) * 0.85, 4)
                for i, cls_name in enumerate(self.classes[:-1])
            }
            any_prob = round(min(0.99, max(sub_probs.values()) + 0.03), 4)
            sub_probs["any"] = any_prob

            outputs.append(
                SliceOutput(
                    scan_image_id=sl.scan_image_id,
                    slice_idx=idx,
                    z_position=round(-20.0 + idx * 5.0, 2),
                    probs=sub_probs,
                    heatmap_path=None,
                    preview_base64=None,
                )
            )

        case_scores = {
            cls_name: round(max(s.probs[cls_name] for s in outputs), 4)
            for cls_name in self.classes
        }
        case_summary, suspicious_slices = build_case_summary_and_flags(
            slices=outputs,
            case_scores=case_scores,
            thresholds=self.recommended_thresholds,
        )

        return CaseInferenceOutput(
            slices=outputs,
            case_scores=case_scores,
            case_summary=case_summary,
            suspicious_slices=suspicious_slices,
            warnings=["Đang chạy ở chế độ MOCK (dữ liệu giả lập cho phát triển/kiểm thử)."],
        )

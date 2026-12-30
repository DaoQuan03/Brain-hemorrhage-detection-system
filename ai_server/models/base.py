"""Giao diện trừu tượng (Abstract Base Class) cho mọi phiên bản model nhận diện ICH.

Khi có phiên bản model mới (v2, v3, ONNX, có Grad-CAM...), chỉ cần tạo class kế thừa
BaseICHModel và gắn decorator @register_model("tên_kiến_trúc").
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


LABEL_NAMES_VI: Dict[str, str] = {
    "epidural": "Ngoài màng cứng (epidural)",
    "intraparenchymal": "Trong nhu mô (intraparenchymal)",
    "intraventricular": "Trong não thất (intraventricular)",
    "subarachnoid": "Dưới nhện (subarachnoid)",
    "subdural": "Dưới màng cứng (subdural)",
    "any": "Bất kỳ xuất huyết (any)",
}


class ModelError(Exception):
    """Lỗi có mã lỗi chuẩn hóa để trả về đúng hợp đồng JSON."""

    def __init__(
        self,
        code: str,
        message: str,
        scan_image_id: Optional[str] = None,
        http_status: int = 422,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.scan_image_id = scan_image_id
        self.http_status = http_status


@dataclass
class SliceInput:
    """Đầu vào 1 lát cắt ảnh CT cho model."""

    scan_image_id: str
    filename: str
    raw_bytes: bytes


@dataclass
class SliceOutput:
    """Kết quả dự đoán cho 1 lát cắt sau khi sắp xếp theo trục Z."""

    scan_image_id: str
    slice_idx: int
    z_position: float
    probs: Dict[str, float]
    is_suspicious: bool = False
    triggered_labels: List[str] = field(default_factory=list)
    top_subtype: Optional[str] = None
    heatmap_path: Optional[str] = None
    heatmap_png_bytes: Optional[bytes] = None
    heatmap_base64: Optional[str] = None
    preview_base64: Optional[str] = None


@dataclass
class CaseInferenceOutput:
    """Kết quả tổng hợp cho toàn bộ 1 Ca chụp."""

    slices: List[SliceOutput]
    case_scores: Dict[str, float]
    case_summary: Dict[str, Any] = field(default_factory=dict)
    suspicious_slices: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def build_case_summary_and_flags(
    slices: List[SliceOutput],
    case_scores: Dict[str, float],
    thresholds: Dict[str, float],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Đánh dấu từng lát cắt nguy cơ và tạo nhận xét tổng hợp toàn ca (ngôn ngữ hỗ trợ, không khẳng định)."""
    subtypes = [
        "epidural",
        "intraparenchymal",
        "intraventricular",
        "subarachnoid",
        "subdural",
    ]
    suspicious_list: List[Dict[str, Any]] = []

    for sl in slices:
        triggered = [
            lbl
            for lbl, p in sl.probs.items()
            if p >= float(thresholds.get(lbl, 0.5))
        ]
        avail_sub = {k: sl.probs[k] for k in subtypes if k in sl.probs}
        top_sub = max(avail_sub, key=avail_sub.get) if avail_sub else None

        sl.triggered_labels = triggered
        sl.is_suspicious = len(triggered) > 0
        sl.top_subtype = top_sub if sl.is_suspicious else None

        if sl.is_suspicious:
            suspicious_list.append(
                {
                    "scan_image_id": sl.scan_image_id,
                    "slice_idx": sl.slice_idx,
                    "z_position": sl.z_position,
                    "any_prob": sl.probs.get("any", 0.0),
                    "top_subtype": top_sub,
                    "top_subtype_prob": avail_sub.get(top_sub, 0.0) if top_sub else 0.0,
                    "triggered_labels": triggered,
                }
            )

    # Sắp xếp danh sách lát nghi ngờ theo xác suất `any` giảm dần
    suspicious_sorted = sorted(
        suspicious_list, key=lambda x: x["any_prob"], reverse=True
    )

    n_total = len(slices)
    n_susp = len(suspicious_sorted)
    susp_indices = [s.slice_idx for s in slices if s.is_suspicious]

    # Tìm lát cắt có `any` cao nhất toàn ca
    top_slice = max(slices, key=lambda s: s.probs.get("any", 0.0)) if slices else None

    case_triggered = [
        lbl
        for lbl, p in case_scores.items()
        if p >= float(thresholds.get(lbl, 0.5))
    ]
    case_sub_scores = {k: case_scores[k] for k in subtypes if k in case_scores}
    case_top_sub = (
        max(case_sub_scores, key=case_sub_scores.get) if case_sub_scores else None
    )

    if n_susp > 0:
        susp_zs = [s.z_position for s in slices if s.is_suspicious]
        z_range = [round(min(susp_zs), 2), round(max(susp_zs), 2)]
    else:
        z_range = None

    # Sinh câu nhận xét hỗ trợ tiếng Việt (tuân thủ AGENTS.md mục 1 & 9)
    if n_susp > 0 or len(case_triggered) > 0:
        sub_vi = (
            LABEL_NAMES_VI.get(case_top_sub, case_top_sub)
            if case_top_sub
            else "Xuất huyết não"
        )
        sub_pct = (
            f"{case_sub_scores.get(case_top_sub, 0.0) * 100:.1f}%"
            if case_top_sub
            else ""
        )
        any_pct = f"{case_scores.get('any', 0.0) * 100:.1f}%"
        if n_susp > 0:
            slice_nums = ", ".join(f"#{i + 1}" for i in susp_indices[:8])
            if len(susp_indices) > 8:
                slice_nums += f" (+{len(susp_indices) - 8} lát khác)"
            note_vi = (
                f"AI nghi ngờ có dấu hiệu xuất huyết trên {n_susp}/{n_total} lát cắt "
                f"(lát {slice_nums}; trục Z: {z_range[0]} → {z_range[1]} mm). "
                f"Toàn ca: mức nghi ngờ tổng thể (any) {any_pct}, loại nổi bật: {sub_vi} ({sub_pct}). "
                "Kết quả AI chỉ mang tính hỗ trợ sàng lọc, cần bác sĩ kiểm tra và xác nhận."
            )
        else:
            note_vi = (
                f"AI ghi nhận điểm tổng hợp toàn ca vượt ngưỡng tham chiếu (any: {any_pct}, nổi bật: {sub_vi} {sub_pct}) "
                f"dù chưa có lát cắt đơn lẻ vượt ngưỡng (lát cao nhất: #{(top_slice.slice_idx + 1) if top_slice else 1}). "
                "Kết quả AI chỉ mang tính hỗ trợ sàng lọc, cần bác sĩ kiểm tra và xác nhận."
            )
    else:
        any_pct = f"{case_scores.get('any', 0.0) * 100:.1f}%"
        note_vi = (
            f"AI chưa phát hiện lát cắt nào vượt ngưỡng nghi ngờ xuất huyết trên toàn bộ {n_total} lát cắt "
            f"(điểm toàn ca any: {any_pct}). "
            "Kết quả AI chỉ mang tính hỗ trợ sàng lọc, bác sĩ là người quyết định cuối cùng."
        )

    summary = {
        "n_total_slices": n_total,
        "n_suspicious_slices": n_susp,
        "suspicious_slice_indices": susp_indices,
        "top_slice_idx": top_slice.slice_idx if top_slice else None,
        "top_scan_image_id": top_slice.scan_image_id if top_slice else None,
        "top_subtype": case_top_sub if (n_susp > 0 or case_triggered) else None,
        "triggered_labels": case_triggered,
        "z_range_mm": z_range,
        "note_vi": note_vi,
    }
    return summary, suspicious_sorted


class BaseICHModel(ABC):
    """Lớp cơ sở cho tất cả các phiên bản model ICH."""

    arch_name: str = "base"
    supports_gradcam: bool = False

    def __init__(self) -> None:
        self.is_loaded: bool = False
        self.version: str = "unknown"
        self.classes: List[str] = [
            "epidural",
            "intraparenchymal",
            "intraventricular",
            "subarachnoid",
            "subdural",
            "any",
        ]
        self.recommended_thresholds: Dict[str, float] = {}
        self.device_str: str = "cpu"
        self.gpu_name: Optional[str] = None

    @abstractmethod
    def load(self, weights_path: str, device: str = "auto", **kwargs: Any) -> None:
        """Nạp trọng số model lên thiết bị (CPU hoặc CUDA GPU)."""

    @abstractmethod
    def predict_case(
        self,
        slices: List[SliceInput],
        include_preview: bool = False,
        include_heatmap: bool = False,
    ) -> CaseInferenceOutput:
        """Chạy suy luận trên toàn bộ danh sách lát cắt của 1 Ca chụp."""

    def generate_heatmap(self, *args: Any, **kwargs: Any) -> Optional[str]:
        """Hook mở rộng cho Grad-CAM (các kiến trúc hỗ trợ sẽ tạo ảnh CAM overlay)."""
        return None

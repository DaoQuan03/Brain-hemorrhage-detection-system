"""Pydantic schemas bám sát hợp đồng JSON 1.0 giữa Backend và AI Server (có mở rộng tóm tắt toàn ca & lát nghi ngờ)."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# ==============================================================================
# 1. REQUEST SCHEMAS (Endpoint by-path / by-url)
# ==============================================================================
class ImagePathItem(BaseModel):
    scan_image_id: str = Field(..., description="ID ảnh CT (ScanImage) phía Backend")
    file_path: str = Field(
        ...,
        description="Đường dẫn file .dcm trên ổ đĩa dùng chung HOẶC URL HTTP(S) để AI Server tải về",
    )


class PredictByPathRequest(BaseModel):
    schema_version: str = Field(default="1.0", description="Phiên bản hợp đồng JSON")
    case_id: str = Field(..., description="ID của ca chụp (Case)")
    images: List[ImagePathItem] = Field(..., description="Danh sách ảnh CT thuộc ca chụp")


# ==============================================================================
# 2. RESPONSE SCHEMAS (Thành công & Lỗi theo đúng hợp đồng + mở rộng tương thích ngược)
# ==============================================================================
class SlicePrediction(BaseModel):
    scan_image_id: str
    slice_idx: int
    z_position: float
    probs: Dict[str, float]
    is_suspicious: bool = False
    triggered_labels: List[str] = Field(default_factory=list)
    top_subtype: Optional[str] = None
    heatmap_path: Optional[str] = None
    # Chỉ điền khi Web UI gửi include_preview=true
    preview_base64: Optional[str] = None
    heatmap_base64: Optional[str] = None


class SuspiciousSliceItem(BaseModel):
    scan_image_id: str
    slice_idx: int
    z_position: float
    any_prob: float
    top_subtype: Optional[str] = None
    top_subtype_prob: float = 0.0
    triggered_labels: List[str] = Field(default_factory=list)
    heatmap_path: Optional[str] = None


class CaseSummary(BaseModel):
    n_total_slices: int
    n_suspicious_slices: int
    suspicious_slice_indices: List[int] = Field(default_factory=list)
    top_slice_idx: Optional[int] = None
    top_scan_image_id: Optional[str] = None
    top_subtype: Optional[str] = None
    triggered_labels: List[str] = Field(default_factory=list)
    z_range_mm: Optional[List[float]] = None
    note_vi: str = ""


class PredictSuccessResponse(BaseModel):
    schema_version: str = "1.0"
    case_id: str
    status: Literal["ok"] = "ok"
    n_slices: int
    slices: List[SlicePrediction]
    case_scores: Dict[str, float]
    case_summary: Optional[CaseSummary] = None
    suspicious_slices: List[SuspiciousSliceItem] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    inference_ms: int


class ErrorDetail(BaseModel):
    code: str
    message: str
    scan_image_id: Optional[str] = None


class PredictErrorResponse(BaseModel):
    schema_version: str = "1.0"
    case_id: Optional[str] = None
    status: Literal["error"] = "error"
    error: ErrorDetail


# ==============================================================================
# 3. HEALTH & MODEL INFO SCHEMAS
# ==============================================================================
class ModelInfoResponse(BaseModel):
    model_arch: str
    version: str
    classes: List[str]
    device: str
    loaded: bool
    supports_gradcam: bool
    recommended_thresholds: Dict[str, float]
    available_architectures: List[str]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str = "pbl6-ich-ai-server"
    schema_version: str = "1.0"
    model_loaded: bool
    model_arch: str
    model_version: str
    device: str
    gpu_name: Optional[str] = None

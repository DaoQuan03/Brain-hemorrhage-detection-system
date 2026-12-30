"""FastAPI AI Server — Nhận ảnh CT DICOM qua HTTP, chạy model nhận diện ICH và trả JSON đúng hợp đồng."""

from __future__ import annotations

import json
import logging
import re
import tempfile
import time
import urllib.request
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from fastapi import Depends, FastAPI, File, Form, Header, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ai_server.config import Settings, load_settings
from ai_server.models import (
    ModelError,
    ModelManager,
    ModelRegistry,
    SliceInput,
)
from ai_server.schemas import (
    ErrorDetail,
    HealthResponse,
    ModelInfoResponse,
    PredictByPathRequest,
    PredictErrorResponse,
    PredictSuccessResponse,
)

STATIC_DIR = Path(__file__).parent / "static"
HEATMAP_ROOT = Path(tempfile.gettempdir()) / "pbl6_ich_heatmaps"
_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_token(value: str, fallback: str = "item") -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", value.strip()).strip("._")
    return cleaned[:96] or fallback


def _error_response(
    *,
    code: str,
    message: str,
    http_status: int,
    case_id: Optional[str] = None,
    scan_image_id: Optional[str] = None,
    schema_version: str = "1.0",
) -> JSONResponse:
    payload = PredictErrorResponse(
        schema_version=schema_version,
        case_id=case_id,
        status="error",
        error=ErrorDetail(
            code=code,
            message=message,
            scan_image_id=scan_image_id,
        ),
    )
    return JSONResponse(status_code=http_status, content=payload.model_dump())


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings or load_settings()

    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("ai_server")
    manager = ModelManager()
    HEATMAP_ROOT.mkdir(parents=True, exist_ok=True)
    request_logs: Deque[Dict[str, Any]] = deque(maxlen=100)

    def _record_event(
        *,
        req_id: str,
        client_ip: str,
        method: str,
        path: str,
        status_code: int,
        duration_ms: int,
        case_id: Optional[str] = None,
        detail: str = "",
    ) -> None:
        outcome = "OK" if 200 <= status_code < 400 else "ERROR"
        entry = {
            "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "req_id": req_id,
            "client_ip": client_ip,
            "method": method,
            "path": path,
            "status_code": status_code,
            "outcome": outcome,
            "case_id": case_id,
            "detail": detail,
            "duration_ms": duration_ms,
        }
        request_logs.appendleft(entry)
        log_fn = logger.info if outcome == "OK" else logger.warning
        log_fn(
            "[%s] req_id=%s ip=%s %s %s -> %s (%dms)%s%s",
            outcome,
            req_id,
            client_ip,
            method,
            path,
            status_code,
            duration_ms,
            f" case_id={case_id}" if case_id else "",
            f" | {detail}" if detail else "",
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            manager.load_model(
                arch_name=cfg.model_arch,
                weights_path=str(cfg.resolved_model_path()),
                device=cfg.device,
                chunk_size=cfg.chunk_size,
            )
        except Exception as exc:
            # Không crash server để /health vẫn báo degraded và dễ debug khi deploy
            logger.error("Khởi động ở trạng thái degraded do lỗi nạp model: %s", exc)
        yield

    app = FastAPI(
        title="PBL6 ICH AI Server",
        description="Dịch vụ AI hỗ trợ phát hiện xuất huyết não (ICH) từ ảnh CT DICOM theo hợp đồng JSON 1.0.",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.model_manager = manager

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins or ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request ID middleware phục vụ truy vết log (AGENTS.md mục 7 — không ghi token/ảnh)
    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        request.state.log_case_id = None
        request.state.log_detail = ""
        client_ip = (
            request.headers.get("CF-Connecting-IP")
            or request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown")
        )
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        response.headers["X-Request-ID"] = req_id

        # Không làm loãng log với file tĩnh CSS/JS
        if not request.url.path.startswith("/static/"):
            _record_event(
                req_id=req_id,
                client_ip=client_ip,
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=elapsed_ms,
                case_id=getattr(request.state, "log_case_id", None),
                detail=getattr(request.state, "log_detail", ""),
            )
        return response

    def verify_api_key(
        request: Request,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> None:
        if cfg.api_key and x_api_key != cfg.api_key:
            request.state.log_detail = "UNAUTHORIZED: Thiếu hoặc sai X-API-Key"
            raise ModelError(
                code="UNAUTHORIZED",
                message="Thiếu hoặc sai X-API-Key",
                http_status=401,
            )

    @app.exception_handler(ModelError)
    async def handle_model_error(request: Request, exc: ModelError):
        request.state.log_detail = f"{exc.code}: {exc.message}"
        return _error_response(
            code=exc.code,
            message=exc.message,
            http_status=exc.http_status,
            scan_image_id=exc.scan_image_id,
            schema_version=cfg.schema_version,
        )

    # ------------------------------------------------------------------
    # STATIC WEB UI
    # ------------------------------------------------------------------
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_ui():
        index_file = STATIC_DIR / "index.html"
        if index_file.is_file():
            return FileResponse(str(index_file))
        return {"message": "PBL6 ICH AI Server đang chạy. Xem tài liệu tại /docs"}

    # ------------------------------------------------------------------
    # DOWNLOAD HEATMAP PNG CHO BACKEND (GET /api/v1/heatmaps/{case_id}/{filename})
    # ------------------------------------------------------------------
    @app.get(
        "/api/v1/heatmaps/{case_token}/{filename}",
        tags=["Inference"],
        dependencies=[Depends(verify_api_key)],
    )
    async def get_heatmap_image(case_token: str, filename: str):
        safe_case = _safe_token(case_token)
        safe_file = _safe_token(filename)
        target = (HEATMAP_ROOT / safe_case / safe_file).resolve()
        try:
            target.relative_to(HEATMAP_ROOT.resolve())
        except ValueError:
            return _error_response(
                code="INVALID_PATH",
                message="Đường dẫn heatmap không hợp lệ",
                http_status=400,
                schema_version=cfg.schema_version,
            )
        if not target.is_file():
            return _error_response(
                code="HEATMAP_NOT_FOUND",
                message="Không tìm thấy ảnh heatmap",
                http_status=404,
                schema_version=cfg.schema_version,
            )
        return FileResponse(str(target), media_type="image/png")

    # ------------------------------------------------------------------
    # HEALTH & MODEL INFO
    # ------------------------------------------------------------------
    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check():
        model = manager.model
        return HealthResponse(
            status="ok" if manager.is_ready else "degraded",
            schema_version=cfg.schema_version,
            model_loaded=manager.is_ready,
            model_arch=model.arch_name if model else cfg.model_arch,
            model_version=model.version if model else "unloaded",
            device=model.device_str if model else cfg.device,
            gpu_name=model.gpu_name if model else None,
        )

    @app.get("/api/v1/models", response_model=ModelInfoResponse, tags=["Models"])
    async def get_model_info():
        model = manager.model
        return ModelInfoResponse(
            model_arch=model.arch_name if model else cfg.model_arch,
            version=model.version if model else "unloaded",
            classes=model.classes if model else [],
            device=model.device_str if model else cfg.device,
            loaded=manager.is_ready,
            supports_gradcam=model.supports_gradcam if model else False,
            recommended_thresholds=model.recommended_thresholds if model else {},
            available_architectures=ModelRegistry.list_architectures(),
        )

    @app.get(
        "/api/v1/logs",
        tags=["System"],
        dependencies=[Depends(verify_api_key)],
    )
    async def get_recent_logs(limit: int = Query(default=30, ge=1, le=100)):
        """Xem nhật ký kết nối gần nhất giữa Backend và AI Server (không chứa bí mật hay nội dung ảnh)."""
        return {
            "count": min(len(request_logs), limit),
            "logs": list(request_logs)[:limit],
        }

    # ------------------------------------------------------------------
    # ENDPOINT 1 (KHUYÊN DÙNG QUA HTTP GIỮA 2 MÁY / COLAB):
    # POST /api/v1/predict (multipart/form-data)
    # ------------------------------------------------------------------
    @app.post(
        "/api/v1/predict",
        response_model=PredictSuccessResponse,
        response_model_exclude_none=False,
        tags=["Inference"],
        dependencies=[Depends(verify_api_key)],
    )
    async def predict_multipart(
        request: Request,
        case_id: str = Form(..., description="ID của ca chụp"),
        files: List[UploadFile] = File(..., description="Danh sách file .dcm của ca chụp"),
        scan_image_ids: Optional[str] = Form(
            default=None,
            description='Chuỗi JSON mảng scan_image_id tương ứng thứ tự files, ví dụ: ["s_1", "s_2"]',
        ),
        include_preview: bool = Query(
            default=False,
            description="Chỉ dùng cho Web UI để trả ảnh PNG Brain-window & CAM xem trước",
        ),
        include_heatmap: bool = Query(
            default=True,
            description="Sinh ảnh khoanh vùng CAM (heatmap_path) cho các lát cắt nghi ngờ xuất huyết",
        ),
    ):
        t0 = time.perf_counter()
        request.state.log_case_id = case_id

        if not files:
            return _error_response(
                code="EMPTY_IMAGES",
                message="Chưa có file ảnh DICOM nào được gửi lên",
                http_status=400,
                case_id=case_id,
                schema_version=cfg.schema_version,
            )

        if len(files) > cfg.max_slices_per_case:
            return _error_response(
                code="TOO_MANY_SLICES",
                message=f"Số lượng lát cắt vượt giới hạn cho phép ({cfg.max_slices_per_case})",
                http_status=400,
                case_id=case_id,
                schema_version=cfg.schema_version,
            )

        parsed_ids: Optional[List[str]] = None
        if scan_image_ids:
            try:
                parsed_ids = json.loads(scan_image_ids)
                if not isinstance(parsed_ids, list) or len(parsed_ids) != len(files):
                    raise ValueError("Độ dài scan_image_ids phải khớp số lượng files")
            except Exception as exc:
                return _error_response(
                    code="INVALID_REQUEST",
                    message=f"scan_image_ids không hợp lệ: {exc}",
                    http_status=400,
                    case_id=case_id,
                    schema_version=cfg.schema_version,
                )

        slice_inputs: List[SliceInput] = []
        for idx, up in enumerate(files):
            img_id = (
                str(parsed_ids[idx])
                if parsed_ids
                else (Path(up.filename or f"slice_{idx}").stem)
            )
            raw = await up.read()
            if len(raw) > cfg.max_file_size_bytes:
                return _error_response(
                    code="FILE_TOO_LARGE",
                    message=f"File vượt quá giới hạn {cfg.max_file_size_mb}MB",
                    http_status=413,
                    case_id=case_id,
                    scan_image_id=img_id,
                    schema_version=cfg.schema_version,
                )
            slice_inputs.append(
                SliceInput(
                    scan_image_id=img_id,
                    filename=up.filename or f"{img_id}.dcm",
                    raw_bytes=raw,
                )
            )

        try:
            model = manager.get_active_model()
            result = model.predict_case(
                slice_inputs,
                include_preview=include_preview,
                include_heatmap=include_heatmap,
            )
        except ModelError as exc:
            request.state.log_detail = f"{exc.code}: {exc.message}" + (
                f" (slice={exc.scan_image_id})" if exc.scan_image_id else ""
            )
            return _error_response(
                code=exc.code,
                message=exc.message,
                http_status=exc.http_status,
                case_id=case_id,
                scan_image_id=exc.scan_image_id,
                schema_version=cfg.schema_version,
            )
        except Exception as exc:
            request.state.log_detail = f"INFERENCE_ERROR: {exc}"
            logger.exception("Lỗi suy luận case_id=%s: %s", case_id, exc)
            return _error_response(
                code="INFERENCE_ERROR",
                message=f"Lỗi trong quá trình suy luận AI: {exc}",
                http_status=500,
                case_id=case_id,
                schema_version=cfg.schema_version,
            )

        if include_heatmap:
            _persist_heatmaps(case_id=case_id, result=result)

        inference_ms = int((time.perf_counter() - t0) * 1000)
        n_susp = result.case_summary.get("n_suspicious_slices", 0)
        any_score = result.case_scores.get("any", 0.0)
        request.state.log_detail = (
            f"uploaded={len(files)} slices={len(result.slices)} "
            f"suspicious={n_susp} any={any_score:.4f}"
        )
        response_data = _build_success_payload(
            schema_version=cfg.schema_version,
            case_id=case_id,
            result=result,
            inference_ms=inference_ms,
            include_preview=include_preview,
        )
        return JSONResponse(status_code=200, content=response_data)

    # ------------------------------------------------------------------
    # ENDPOINT 2 (HỢP ĐỒNG JSON GỐC BY-PATH / BY-URL):
    # POST /api/v1/predict/by-path (application/json)
    # ------------------------------------------------------------------
    @app.post(
        "/api/v1/predict/by-path",
        response_model=PredictSuccessResponse,
        tags=["Inference"],
        dependencies=[Depends(verify_api_key)],
    )
    async def predict_by_path(
        body: PredictByPathRequest,
        include_heatmap: bool = Query(
            default=True,
            description="Sinh ảnh khoanh vùng CAM (heatmap_path) cho các lát cắt nghi ngờ",
        ),
    ):
        t0 = time.perf_counter()

        if not body.images:
            return _error_response(
                code="EMPTY_IMAGES",
                message="Danh sách images trong request đang trống",
                http_status=400,
                case_id=body.case_id,
                schema_version=cfg.schema_version,
            )

        if len(body.images) > cfg.max_slices_per_case:
            return _error_response(
                code="TOO_MANY_SLICES",
                message=f"Số lượng lát cắt vượt giới hạn cho phép ({cfg.max_slices_per_case})",
                http_status=400,
                case_id=body.case_id,
                schema_version=cfg.schema_version,
            )

        slice_inputs: List[SliceInput] = []
        allowed_root = (
            Path(cfg.allowed_data_dir).resolve() if cfg.allowed_data_dir else None
        )

        for item in body.images:
            try:
                raw = _read_slice_source(
                    file_path=item.file_path,
                    allowed_root=allowed_root,
                    max_bytes=cfg.max_file_size_bytes,
                )
            except ModelError as exc:
                return _error_response(
                    code=exc.code,
                    message=exc.message,
                    http_status=exc.http_status,
                    case_id=body.case_id,
                    scan_image_id=item.scan_image_id,
                    schema_version=cfg.schema_version,
                )

            slice_inputs.append(
                SliceInput(
                    scan_image_id=item.scan_image_id,
                    filename=Path(item.file_path).name,
                    raw_bytes=raw,
                )
            )

        try:
            model = manager.get_active_model()
            result = model.predict_case(
                slice_inputs,
                include_preview=False,
                include_heatmap=include_heatmap,
            )
        except ModelError as exc:
            return _error_response(
                code=exc.code,
                message=exc.message,
                http_status=exc.http_status,
                case_id=body.case_id,
                scan_image_id=exc.scan_image_id,
                schema_version=cfg.schema_version,
            )
        except Exception as exc:
            logger.exception("Lỗi suy luận by-path case_id=%s: %s", body.case_id, exc)
            return _error_response(
                code="INFERENCE_ERROR",
                message=f"Lỗi trong quá trình suy luận AI: {exc}",
                http_status=500,
                case_id=body.case_id,
                schema_version=cfg.schema_version,
            )

        if include_heatmap:
            _persist_heatmaps(case_id=body.case_id, result=result)

        inference_ms = int((time.perf_counter() - t0) * 1000)
        response_data = _build_success_payload(
            schema_version=cfg.schema_version,
            case_id=body.case_id,
            result=result,
            inference_ms=inference_ms,
            include_preview=False,
        )
        return JSONResponse(status_code=200, content=response_data)

    return app


def _persist_heatmaps(case_id: str, result) -> None:
    """Lưu ảnh CAM PNG tạm để Backend có thể tải qua endpoint GET /api/v1/heatmaps/{case}/{file}."""
    safe_case = _safe_token(case_id, fallback="case")
    case_dir = HEATMAP_ROOT / safe_case
    heatmap_map = {}

    for sl in result.slices:
        if sl.heatmap_png_bytes:
            case_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{_safe_token(sl.scan_image_id, fallback=f's_{sl.slice_idx}')}_cam.png"
            (case_dir / fname).write_bytes(sl.heatmap_png_bytes)
            sl.heatmap_path = f"/api/v1/heatmaps/{safe_case}/{fname}"
            heatmap_map[sl.scan_image_id] = sl.heatmap_path

    for item in result.suspicious_slices:
        if item["scan_image_id"] in heatmap_map:
            item["heatmap_path"] = heatmap_map[item["scan_image_id"]]


def _read_slice_source(
    file_path: str,
    allowed_root: Optional[Path],
    max_bytes: int,
) -> bytes:
    """Đọc file DICOM từ URL HTTP(S) hoặc đường dẫn ổ đĩa (có chống path traversal)."""
    if file_path.startswith(("http://", "https://")):
        try:
            with urllib.request.urlopen(file_path, timeout=30) as resp:
                raw = resp.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise ModelError(
                    code="FILE_TOO_LARGE",
                    message="File tải từ URL vượt quá dung lượng cho phép",
                    http_status=413,
                )
            return raw
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(
                code="SLICE_UNREADABLE",
                message=f"Không tải được file DICOM từ URL: {exc}",
                http_status=422,
            ) from exc

    # Chống đường dẫn kiểu ../ nếu đã cấu hình AI_ALLOWED_DATA_DIR
    if ".." in Path(file_path).parts:
        raise ModelError(
            code="INVALID_PATH",
            message="Đường dẫn file không hợp lệ",
            http_status=400,
        )

    resolved = Path(file_path).resolve()
    if allowed_root is not None:
        try:
            resolved.relative_to(allowed_root)
        except ValueError as exc:
            raise ModelError(
                code="INVALID_PATH",
                message="Đường dẫn nằm ngoài thư mục dữ liệu được phép",
                http_status=403,
            ) from exc

    if not resolved.is_file():
        raise ModelError(
            code="SLICE_UNREADABLE",
            message=f"Không tìm thấy file DICOM: {file_path}",
            http_status=422,
        )

    if resolved.stat().st_size > max_bytes:
        raise ModelError(
            code="FILE_TOO_LARGE",
            message="File vượt quá dung lượng cho phép",
            http_status=413,
        )

    return resolved.read_bytes()


def _build_success_payload(
    *,
    schema_version: str,
    case_id: str,
    result,
    inference_ms: int,
    include_preview: bool,
) -> dict:
    slices_payload = []
    for s in result.slices:
        item = {
            "scan_image_id": s.scan_image_id,
            "slice_idx": s.slice_idx,
            "z_position": s.z_position,
            "probs": s.probs,
            "is_suspicious": s.is_suspicious,
            "triggered_labels": s.triggered_labels,
            "top_subtype": s.top_subtype,
            "heatmap_path": s.heatmap_path,
        }
        if include_preview:
            if s.preview_base64:
                item["preview_base64"] = s.preview_base64
            if s.heatmap_base64:
                item["heatmap_base64"] = s.heatmap_base64
        slices_payload.append(item)

    return {
        "schema_version": schema_version,
        "case_id": case_id,
        "status": "ok",
        "n_slices": len(slices_payload),
        "slices": slices_payload,
        "case_scores": result.case_scores,
        "case_summary": result.case_summary,
        "suspicious_slices": result.suspicious_slices,
        "warnings": result.warnings,
        "inference_ms": inference_ms,
    }


app = create_app()

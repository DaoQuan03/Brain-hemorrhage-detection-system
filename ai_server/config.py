"""Cấu hình ứng dụng đọc từ biến môi trường (không hardcode bí mật hay địa chỉ máy)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


def _parse_csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    # Server
    host: str = os.getenv("AI_HOST", "0.0.0.0")
    port: int = int(os.getenv("AI_PORT", "8000"))
    log_level: str = os.getenv("AI_LOG_LEVEL", "INFO")

    # Model plugin configuration (đổi version chỉ cần sửa biến môi trường)
    model_arch: str = os.getenv("MODEL_ARCH", "ich_ensemble_v2")
    model_path: str = os.getenv("MODEL_PATH", "rsna_ich_full512_ens_deploy.pt")
    device: str = os.getenv("AI_DEVICE", "auto")  # auto | cuda | cpu
    chunk_size: int = int(os.getenv("AI_CHUNK_SIZE", "32"))

    # Security & Limits
    api_key: str = os.getenv("AI_API_KEY", "")  # Để trống nếu chạy dev nội bộ; production nên đặt
    cors_origins: List[str] = field(
        default_factory=lambda: _parse_csv(os.getenv("AI_CORS_ORIGINS", "*"))
    )
    max_file_size_mb: int = int(os.getenv("AI_MAX_FILE_SIZE_MB", "50"))
    max_slices_per_case: int = int(os.getenv("AI_MAX_SLICES_PER_CASE", "1000"))

    # Cho phép thư mục gốc đọc file khi dùng endpoint by-path (chống path traversal ../)
    allowed_data_dir: str = os.getenv("AI_ALLOWED_DATA_DIR", "")

    # Schema version theo hợp đồng JSON với Backend
    schema_version: str = "1.0"

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    def resolved_model_path(self) -> Path:
        return Path(self.model_path).expanduser().resolve()


def load_settings() -> Settings:
    """Tải biến môi trường từ .env (nếu có python-dotenv) rồi khởi tạo Settings."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    return Settings()

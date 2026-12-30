"""Gói quản lý các kiến trúc model AI theo cơ chế plugin (dễ nâng cấp v2, v3...)."""

from ai_server.models.base import (
    BaseICHModel,
    CaseInferenceOutput,
    ModelError,
    SliceInput,
    SliceOutput,
)
from ai_server.models.registry import ModelManager, ModelRegistry, register_model

# Import để tự động đăng ký các kiến trúc có sẵn vào ModelRegistry
from ai_server.models import ich_2stage_v1, ich_ensemble_v2, mock_model  # noqa: F401

__all__ = [
    "BaseICHModel",
    "CaseInferenceOutput",
    "ModelError",
    "ModelManager",
    "ModelRegistry",
    "SliceInput",
    "SliceOutput",
    "register_model",
]

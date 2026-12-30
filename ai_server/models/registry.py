"""ModelRegistry & ModelManager: quản lý, đăng ký và thay thế các phiên bản model."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, List, Optional, Type

from ai_server.models.base import BaseICHModel, ModelError

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Bảng đăng ký các kiến trúc model theo tên (plugin registry)."""

    _registry: Dict[str, Type[BaseICHModel]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Type[BaseICHModel]], Type[BaseICHModel]]:
        def decorator(model_cls: Type[BaseICHModel]) -> Type[BaseICHModel]:
            model_cls.arch_name = name
            cls._registry[name] = model_cls
            return model_cls

        return decorator

    @classmethod
    def create(cls, name: str) -> BaseICHModel:
        if name not in cls._registry:
            available = ", ".join(sorted(cls._registry.keys()))
            raise ModelError(
                code="UNKNOWN_MODEL_ARCH",
                message=f"Không tìm thấy kiến trúc model '{name}'. Các kiến trúc hợp lệ: {available}",
                http_status=500,
            )
        return cls._registry[name]()

    @classmethod
    def list_architectures(cls) -> List[str]:
        return sorted(cls._registry.keys())


register_model = ModelRegistry.register


class ModelManager:
    """Giữ instance model đang hoạt động, đảm bảo an toàn đa luồng khi suy luận hoặc nạp lại."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model: Optional[BaseICHModel] = None
        self._load_error: Optional[str] = None

    @property
    def model(self) -> Optional[BaseICHModel]:
        return self._model

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._model.is_loaded

    def load_model(
        self,
        arch_name: str,
        weights_path: str,
        device: str = "auto",
        **kwargs: Any,
    ) -> BaseICHModel:
        with self._lock:
            logger.info(
                "Đang nạp model arch=%s từ %s (device=%s)...",
                arch_name,
                weights_path,
                device,
            )
            instance = ModelRegistry.create(arch_name)
            try:
                instance.load(weights_path=weights_path, device=device, **kwargs)
                self._model = instance
                self._load_error = None
                logger.info(
                    "Nạp model thành công: arch=%s version=%s device=%s",
                    instance.arch_name,
                    instance.version,
                    instance.device_str,
                )
                return instance
            except Exception as exc:
                self._load_error = str(exc)
                logger.exception("Lỗi khi nạp model %s: %s", arch_name, exc)
                raise

    def get_active_model(self) -> BaseICHModel:
        if not self.is_ready or self._model is None:
            detail = f" ({self._load_error})" if self._load_error else ""
            raise ModelError(
                code="MODEL_NOT_LOADED",
                message=f"Model AI chưa sẵn sàng{detail}",
                http_status=503,
            )
        return self._model

"""Bộ test tự động cho PBL6 AI Server (kiểm tra hợp đồng JSON, bảo mật, mã lỗi và plugin model)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai_server.config import Settings
from ai_server.main import create_app
from ai_server.models import BaseICHModel, CaseInferenceOutput, ModelRegistry, SliceInput, SliceOutput


@pytest.fixture()
def client(tmp_path: Path):
    settings = Settings(
        model_arch="mock",
        model_path=str(tmp_path / "unused.pt"),
        api_key="test-secret-key",
        allowed_data_dir=str(tmp_path),
    )
    app = create_app(settings=settings)
    with TestClient(app) as tc:
        yield tc, tmp_path


def test_health_and_ui(client):
    tc, _ = client
    res = tc.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_arch"] == "mock"
    assert body["schema_version"] == "1.0"

    ui_res = tc.get("/")
    assert ui_res.status_code == 200
    assert "PBL6" in ui_res.text


def test_models_endpoint(client):
    tc, _ = client
    res = tc.get("/api/v1/models")
    assert res.status_code == 200
    body = res.json()
    assert "ich_2stage_v1" in body["available_architectures"]
    assert "ich_ensemble_v2" in body["available_architectures"]
    assert "mock" in body["available_architectures"]
    assert body["supports_gradcam"] is False
    assert len(body["classes"]) == 6


def test_predict_multipart_requires_api_key(client):
    tc, _ = client
    res = tc.post(
        "/api/v1/predict",
        data={"case_id": "c_000123"},
        files=[("files", ("s_000451.dcm", b"DICOM_MOCK_BYTES_1", "application/dicom"))],
    )
    assert res.status_code == 401
    body = res.json()
    assert body["status"] == "error"
    assert body["error"]["code"] == "UNAUTHORIZED"


def test_predict_multipart_success_exact_contract(client):
    tc, _ = client
    res = tc.post(
        "/api/v1/predict",
        headers={"X-API-Key": "test-secret-key"},
        data={
            "case_id": "c_000123",
            "scan_image_ids": json.dumps(["s_000451", "s_000452"]),
        },
        files=[
            ("files", ("s_000451.dcm", b"DICOM_MOCK_SLICE_ONE", "application/dicom")),
            ("files", ("s_000452.dcm", b"DICOM_MOCK_SLICE_TWO", "application/dicom")),
        ],
    )
    assert res.status_code == 200
    body = res.json()
    assert body["schema_version"] == "1.0"
    assert body["case_id"] == "c_000123"
    assert body["status"] == "ok"
    assert body["n_slices"] == 2
    assert len(body["slices"]) == 2
    assert isinstance(body["inference_ms"], int)

    expected_labels = {
        "epidural",
        "intraparenchymal",
        "intraventricular",
        "subarachnoid",
        "subdural",
        "any",
    }
    for idx, sl in enumerate(body["slices"]):
        assert sl["slice_idx"] == idx
        assert sl["heatmap_path"] is None
        assert set(sl["probs"].keys()) == expected_labels
        assert "preview_base64" not in sl

    # case_scores phải bằng max trên các lát cắt cho từng nhãn (mock model)
    for lbl in expected_labels:
        max_val = max(sl["probs"][lbl] for sl in body["slices"])
        assert body["case_scores"][lbl] == pytest.approx(max_val)

    # Kiểm tra các trường mở rộng: tóm tắt toàn ca & danh sách lát cắt nguy cơ
    assert "case_summary" in body
    assert body["case_summary"]["n_total_slices"] == 2
    assert isinstance(body["case_summary"]["note_vi"], str)
    assert isinstance(body["suspicious_slices"], list)


def test_predict_multipart_corrupt_slice_error_contract(client):
    tc, _ = client
    res = tc.post(
        "/api/v1/predict",
        headers={"X-API-Key": "test-secret-key"},
        data={
            "case_id": "c_000123",
            "scan_image_ids": json.dumps(["s_000451", "s_000452"]),
        },
        files=[
            ("files", ("s_000451.dcm", b"DICOM_MOCK_OK", "application/dicom")),
            ("files", ("s_000452.dcm", b"CORRUPT_FILE", "application/dicom")),
        ],
    )
    assert res.status_code == 422
    body = res.json()
    assert body == {
        "schema_version": "1.0",
        "case_id": "c_000123",
        "status": "error",
        "error": {
            "code": "SLICE_UNREADABLE",
            "message": "Không đọc được file DICOM",
            "scan_image_id": "s_000452",
        },
    }


def test_predict_by_path_success_and_path_traversal_blocked(client):
    tc, tmp_path = client
    f1 = tmp_path / "s_000451.dcm"
    f2 = tmp_path / "s_000452.dcm"
    f1.write_bytes(b"DICOM_BYTES_A")
    f2.write_bytes(b"DICOM_BYTES_B")

    res = tc.post(
        "/api/v1/predict/by-path",
        headers={"X-API-Key": "test-secret-key"},
        json={
            "schema_version": "1.0",
            "case_id": "c_000123",
            "images": [
                {"scan_image_id": "s_000451", "file_path": str(f1)},
                {"scan_image_id": "s_000452", "file_path": str(f2)},
            ],
        },
    )
    assert res.status_code == 200
    assert res.json()["n_slices"] == 2

    # Kiểm tra chặn path traversal ../
    bad_res = tc.post(
        "/api/v1/predict/by-path",
        headers={"X-API-Key": "test-secret-key"},
        json={
            "schema_version": "1.0",
            "case_id": "c_000123",
            "images": [
                {"scan_image_id": "s_bad", "file_path": "../secret.dcm"},
            ],
        },
    )
    assert bad_res.status_code == 400
    assert bad_res.json()["error"]["code"] == "INVALID_PATH"


def test_pluggable_model_registry():
    @ModelRegistry.register("dummy_v2_test")
    class DummyV2(BaseICHModel):
        def load(self, weights_path: str, device: str = "auto", **kwargs):
            self.version = "2.0.0"
            self.is_loaded = True

        def predict_case(self, slices: list[SliceInput], **kwargs) -> CaseInferenceOutput:
            return CaseInferenceOutput(slices=[], case_scores={}, warnings=[])

    instance = ModelRegistry.create("dummy_v2_test")
    assert instance.arch_name == "dummy_v2_test"
    instance.load("unused.pt")
    assert instance.version == "2.0.0"

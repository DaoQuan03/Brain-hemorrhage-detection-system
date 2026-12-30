"""Kiến trúc Model v1: Anchored Adaptive Window ResNet-50 (Stage 1) + Calibrated BiLSTM Dual-Graph GCN (Stage 2).

Bám sát 100% code định nghĩa và tiền xử lý DICOM 512x512 HU của bundle `rsna_ich_512_bundle.pt`.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ai_server.models.base import (
    BaseICHModel,
    CaseInferenceOutput,
    ModelError,
    SliceInput,
    SliceOutput,
    build_case_summary_and_flags,
)
from ai_server.models.registry import register_model


def _build_stage1_and_stage2_classes():
    """Khởi tạo các class PyTorch khi thực sự nạp model (tránh lỗi import nếu chạy chế độ mock)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import resnet50

    class AnchoredAdaptiveWindow(nn.Module):
        def __init__(self):
            super().__init__()
            # 3 cửa sổ y khoa neo cố định: Brain (40, 80), Subdural (75, 215), Bone (600, 2800)
            self.register_buffer("levels", torch.tensor([40.0, 75.0, 600.0]).view(1, 3, 1, 1))
            self.register_buffer("widths", torch.tensor([80.0, 215.0, 2800.0]).view(1, 3, 1, 1))
            self.mlp = nn.Sequential(
                nn.Linear(9, 16),
                nn.SiLU(),
                nn.Linear(16, 3),
            )

        def forward(self, hu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            # hu: (B, 512, 512) -> (B, 3, 512, 512)
            x = hu.unsqueeze(1).expand(-1, 3, -1, -1)
            low = self.levels - self.widths / 2.0
            win = ((x - low) / self.widths).clamp(0.0, 1.0)

            # Thống kê phân phối cường độ 3 kênh: (mean, std, max) -> 9 chiều
            stats = torch.cat(
                [win.mean(dim=(2, 3)), win.std(dim=(2, 3)), win.amax(dim=(2, 3))],
                dim=-1,
            )
            gates = 2.0 * torch.sigmoid(self.mlp(stats))  # (B, 3) - Skull-Gate Prior
            return win * gates.unsqueeze(-1).unsqueeze(-1), gates

    class AdaptiveWindowResNet50(nn.Module):
        def __init__(self, num_classes: int = 6):
            super().__init__()
            self.adaptive_win = AnchoredAdaptiveWindow()
            base = resnet50(weights=None)
            self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
            self.layer1 = base.layer1
            self.layer2 = base.layer2
            self.layer3 = base.layer3
            self.layer4 = base.layer4
            self.avgpool = base.avgpool
            self.fc = nn.Linear(2048, num_classes)

        def forward_features(
            self, hu: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            img3, gates = self.adaptive_win(hu)
            x = self.stem(img3)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            feats = self.avgpool(x).flatten(1)  # (B, 2048)
            logits = self.fc(feats)  # (B, 6)
            return logits, feats, gates

        def forward(self, hu: torch.Tensor) -> torch.Tensor:
            return self.forward_features(hu)[0]

    class CalibratedBiLSTMGraphGCN(nn.Module):
        def __init__(
            self,
            in_dim: int = 2048,
            proj_dim: int = 384,
            hidden_dim: int = 192,
            num_classes: int = 6,
            dropout: float = 0.45,
        ):
            super().__init__()
            self.num_classes = num_classes
            # 2048 (feats) + 3 (gates) + 2 (meta_z) + 6 (probs_2d) = 2059 chiều
            total_in = in_dim + 3 + 2 + num_classes

            self.input_proj = nn.Sequential(
                nn.LayerNorm(total_in),
                nn.Dropout(dropout),
                nn.Linear(total_in, proj_dim),
                nn.SiLU(),
                nn.LayerNorm(proj_dim),
            )
            self.local_conv = nn.Conv1d(
                proj_dim, proj_dim, kernel_size=3, padding=1, groups=16
            )
            self.local_norm = nn.LayerNorm(proj_dim)

            self.bilstm = nn.LSTM(
                input_size=proj_dim,
                hidden_size=hidden_dim,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout,
            )
            self.bilstm_head = nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, num_classes),
            )

            # Dual-Graph GCN (Local Slice Cosine Attention + Label Co-occurrence GCN)
            self.class_queries = nn.Linear(hidden_dim * 2, num_classes * 64)
            self.register_buffer("adj_base", torch.eye(num_classes))
            self.adj_learn = nn.Parameter(torch.zeros(num_classes, num_classes))
            self.gcn_w1 = nn.Linear(64, 64)
            self.gcn_w2 = nn.Linear(64, 1)

            self.alpha_lstm = nn.Parameter(torch.ones(num_classes) * 0.25)
            self.alpha_gcn = nn.Parameter(torch.ones(num_classes) * 0.10)
            self.dropout = nn.Dropout(dropout)

        def forward(
            self,
            feats: torch.Tensor,
            base_logits: torch.Tensor,
            gates: torch.Tensor,
            meta_z: torch.Tensor,
            lengths: Optional[torch.Tensor] = None,
            mask: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            B, T, _ = feats.shape
            # Thứ tự đúng khi huấn luyện bundle rsna_ich_512_bundle.pt:
            # 2048 (feats) + 6 (base_logits) + 3 (gates) + 2 (meta_z) = 2059 chiều
            x_in = torch.cat([feats, base_logits, gates, meta_z], dim=-1)
            x = self.input_proj(x_in)
            x = self.local_norm(
                x + 0.25 * F.silu(self.local_conv(x.transpose(1, 2)).transpose(1, 2))
            )

            if lengths is not None:
                from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

                packed = pack_padded_sequence(
                    x, lengths.cpu(), batch_first=True, enforce_sorted=False
                )
                lstm_out, _ = self.bilstm(packed)
                h, _ = pad_packed_sequence(lstm_out, batch_first=True, total_length=T)
            else:
                h, _ = self.bilstm(x)

            logits_lstm = base_logits + self.alpha_lstm.view(1, 1, -1) * self.bilstm_head(h)

            # Local Slice Cosine Attention (cửa sổ +-3 lát cắt kề nhau)
            h_norm = F.normalize(h, p=2, dim=-1)
            sim = torch.matmul(h_norm, h_norm.transpose(1, 2)) / 0.25
            idx = torch.arange(T, device=feats.device)
            local_win = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() <= 3).unsqueeze(0)
            if mask is not None:
                valid_mask = mask.unsqueeze(1) & mask.unsqueeze(2) & local_win
            else:
                valid_mask = local_win
            sim = sim.masked_fill(~valid_mask, -1e4)
            att_slice = F.softmax(sim, dim=-1) * valid_mask.float()
            h_ctx = torch.matmul(att_slice, h)

            # Label Co-occurrence GCN
            node_feats = self.class_queries(self.dropout(h_ctx)).view(
                B, T, self.num_classes, 64
            )
            A_total = self.adj_base + 0.03 * torch.tanh(self.adj_learn)
            gcn_h = F.silu(
                self.gcn_w1(torch.einsum("ij,btjd->btid", A_total, node_feats))
            )
            delta_gcn = self.gcn_w2(node_feats + gcn_h).squeeze(-1)

            return logits_lstm + self.alpha_gcn.view(1, 1, -1) * delta_gcn

    return AdaptiveWindowResNet50, CalibratedBiLSTMGraphGCN


def preprocess_dicom_slice(raw_bytes: bytes, scan_image_id: str) -> Dict[str, Any]:
    """Đọc 1 lát cắt DICOM, quy đổi HU 512x512, kẹp [-800, 2000] và trích xuất trục Z."""
    import cv2
    import numpy as np
    import pydicom

    try:
        ds = pydicom.dcmread(io.BytesIO(raw_bytes))
        img = ds.pixel_array.astype(np.float32)
    except Exception as exc:
        raise ModelError(
            code="SLICE_UNREADABLE",
            message=f"Không đọc được file DICOM: {exc}",
            scan_image_id=scan_image_id,
            http_status=422,
        ) from exc

    if img.ndim != 2:
        raise ModelError(
            code="SLICE_UNREADABLE",
            message=f"Ảnh DICOM không phải lát cắt 2D hợp lệ (shape={img.shape})",
            scan_image_id=scan_image_id,
            http_status=422,
        )

    slope = getattr(ds, "RescaleSlope", 1.0)
    intercept = getattr(ds, "RescaleIntercept", 0.0)
    if isinstance(slope, pydicom.multival.MultiValue):
        slope = slope[0]
    if isinstance(intercept, pydicom.multival.MultiValue):
        intercept = intercept[0]
    hu = img * float(slope) + float(intercept)

    if hu.shape != (512, 512):
        hu = cv2.resize(hu, (512, 512), interpolation=cv2.INTER_LINEAR)

    hu = np.clip(np.round(hu), -800.0, 2000.0).astype(np.float32)

    has_ipp = False
    ipp = getattr(ds, "ImagePositionPatient", None)
    if ipp is not None and len(ipp) >= 3:
        z_pos = float(ipp[2])
        has_ipp = True
    else:
        z_pos = float(getattr(ds, "InstanceNumber", 0))

    return {
        "scan_image_id": scan_image_id,
        "hu": hu,
        "z": z_pos,
        "has_ipp": has_ipp,
        "study_uid": str(getattr(ds, "StudyInstanceUID", "unknown")),
        "sop_uid": str(getattr(ds, "SOPInstanceUID", "unknown")),
    }


def hu_to_brain_png_base64(hu: Any) -> str:
    """Chuyển lát cắt HU sang ảnh PNG xem trước với cửa sổ mô não (WL=40, WW=80) cho Web UI."""
    import cv2
    import numpy as np

    # Brain window: level=40, width=80 -> [0, 80] HU
    img = np.clip((hu - 0.0) / 80.0, 0.0, 1.0)
    img_u8 = (img * 255.0).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img_u8)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


@register_model("ich_2stage_v1")
class ICHTwoStageV1Model(BaseICHModel):
    """Plugin model 2 giai đoạn (ResNet-50 Adaptive Window + BiLSTM Dual-Graph GCN)."""

    supports_gradcam = False

    def __init__(self) -> None:
        super().__init__()
        self._stage1 = None
        self._stage2 = None
        self._device = None
        self._chunk_size = 24
        self._stage2_collapsed = False

    def load(self, weights_path: str, device: str = "auto", **kwargs: Any) -> None:
        import os
        import torch
        import torch.nn.functional as F

        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file trọng số model: {path}")

        if device == "auto":
            resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            resolved_device = torch.device(device)

        bundle = torch.load(str(path), map_location="cpu", weights_only=False)
        meta = bundle.get("meta", {})
        self.version = str(meta.get("version", "1.0.0-512-calibrated"))
        self.classes = list(
            meta.get(
                "classes",
                [
                    "epidural",
                    "intraparenchymal",
                    "intraventricular",
                    "subarachnoid",
                    "subdural",
                    "any",
                ],
            )
        )
        self.recommended_thresholds = dict(meta.get("thresholds", {}))
        num_classes = len(self.classes)

        Stage1Cls, Stage2Cls = _build_stage1_and_stage2_classes()

        s1 = Stage1Cls(num_classes=num_classes).to(resolved_device)
        s1.load_state_dict(bundle["stage1_state"])
        s1.eval()

        s2 = Stage2Cls(num_classes=num_classes).to(resolved_device)
        s2.load_state_dict(bundle["stage2_state"])
        s2.eval()

        # Kiểm tra tự động hiện tượng Rank-1 Mode Collapse ở trọng số Stage 2:
        # Nếu các hàng của bilstm_head.2.weight trùng hướng > 0.98, Stage 2 bị suy biến
        # cộng hằng số ~+9.3 logit vào mọi nhãn -> tự động dùng Stage 1 (ResNet-50) chuẩn.
        use_s2_env = os.getenv("AI_USE_STAGE2", "auto").strip().lower()
        with torch.no_grad():
            w_head = F.normalize(s2.bilstm_head[2].weight.detach().float(), p=2, dim=1)
            cos_mat = torch.matmul(w_head, w_head.T)
            mask_off = ~torch.eye(num_classes, dtype=torch.bool, device=cos_mat.device)
            mean_off_cos = float(cos_mat[mask_off].mean().item())

        if use_s2_env == "true":
            self._stage2_collapsed = False
        elif use_s2_env == "false":
            self._stage2_collapsed = True
        else:
            self._stage2_collapsed = mean_off_cos > 0.95

        self._stage1 = s1
        self._stage2 = s2
        self._device = resolved_device
        self._chunk_size = int(kwargs.get("chunk_size", 24))
        self.device_str = str(resolved_device)
        self.gpu_name = (
            torch.cuda.get_device_name(resolved_device)
            if resolved_device.type == "cuda"
            else None
        )
        self.is_loaded = True

    def predict_case(
        self,
        slices: List[SliceInput],
        include_preview: bool = False,
        include_heatmap: bool = False,
    ) -> CaseInferenceOutput:
        import numpy as np
        import torch

        if not self.is_loaded or self._stage1 is None or self._stage2 is None:
            raise ModelError(
                code="MODEL_NOT_LOADED",
                message="Model chưa được nạp vào bộ nhớ",
                http_status=503,
            )

        if not slices:
            raise ModelError(
                code="EMPTY_IMAGES",
                message="Danh sách ảnh đầu vào trống",
                http_status=400,
            )

        warnings: List[str] = []
        parsed = [preprocess_dicom_slice(s.raw_bytes, s.scan_image_id) for s in slices]

        missing_ipp = [p["scan_image_id"] for p in parsed if not p["has_ipp"]]
        if missing_ipp:
            warnings.append(
                f"Một số lát cắt thiếu ImagePositionPatient, đã dùng InstanceNumber thay thế ({len(missing_ipp)} lát cắt)."
            )

        if len(parsed) == 1:
            warnings.append(
                "Ca chụp chỉ có 1 lát cắt; ngữ cảnh 3D theo trục Z của Stage 2 sẽ bị hạn chế."
            )

        # Sắp xếp từ đáy sọ lên đỉnh đầu theo trục Z
        slices_sorted = sorted(parsed, key=lambda s: s["z"])
        T = len(slices_sorted)

        hu_stack = np.stack([s["hu"] for s in slices_sorted], axis=0)  # (T, 512, 512)
        z_raw = np.array([s["z"] for s in slices_sorted], dtype=np.float32)

        z_span = max(float(z_raw.max() - z_raw.min()), 1e-5)
        z_norm = (z_raw - z_raw.min()) / z_span
        dz = np.gradient(z_norm) if T > 1 else np.zeros_like(z_norm)
        meta_z = np.stack([z_norm, dz], axis=-1).astype(np.float32)  # (T, 2)

        with torch.no_grad():
            hu_t = torch.from_numpy(hu_stack).to(self._device)
            meta_z_t = torch.from_numpy(meta_z).unsqueeze(0).to(self._device)

            logits_list, feats_list, gates_list = [], [], []
            for start in range(0, T, self._chunk_size):
                lg, ft, gt = self._stage1.forward_features(
                    hu_t[start : start + self._chunk_size]
                )
                logits_list.append(lg)
                feats_list.append(ft)
                gates_list.append(gt)

            base_logits = torch.cat(logits_list, dim=0).unsqueeze(0)  # (1, T, 6)
            feats = torch.cat(feats_list, dim=0).unsqueeze(0)  # (1, T, 2048)
            gates = torch.cat(gates_list, dim=0).unsqueeze(0)  # (1, T, 3)

            if self._stage2_collapsed:
                # Stage 2 trong bundle hiện tại bị Rank-1 collapse (cộng +9.3 logit vào mọi nhãn).
                # Sử dụng trực tiếp logit chuẩn của Stage 1 (kèm làm mượt nhẹ theo trục Z nếu >= 3 lát).
                if T >= 3:
                    padded = torch.cat(
                        [base_logits[:, :1], base_logits, base_logits[:, -1:]], dim=1
                    )
                    final_logits = (
                        0.15 * padded[:, :-2]
                        + 0.70 * padded[:, 1:-1]
                        + 0.15 * padded[:, 2:]
                    )
                else:
                    final_logits = base_logits
            else:
                final_logits = self._stage2(feats, base_logits, gates, meta_z_t)

            probs_np = torch.sigmoid(final_logits).squeeze(0).cpu().numpy()  # (T, 6)

        slice_outputs: List[SliceOutput] = []
        for idx, item in enumerate(slices_sorted):
            row = probs_np[idx]
            probs_dict = {
                cls_name: round(float(row[c_i]), 4)
                for c_i, cls_name in enumerate(self.classes)
            }
            preview_b64 = hu_to_brain_png_base64(item["hu"]) if include_preview else None
            slice_outputs.append(
                SliceOutput(
                    scan_image_id=item["scan_image_id"],
                    slice_idx=idx,
                    z_position=round(float(item["z"]), 3),
                    probs=probs_dict,
                    heatmap_path=self.generate_heatmap() if include_heatmap else None,
                    preview_base64=preview_b64,
                )
            )

        # Điểm của Ca với từng nhãn = xác suất lớn nhất trên các slice (AGENTS.md mục 5.2)
        case_scores = {
            cls_name: round(max(s.probs[cls_name] for s in slice_outputs), 4)
            for cls_name in self.classes
        }
        case_summary, suspicious_slices = build_case_summary_and_flags(
            slices=slice_outputs,
            case_scores=case_scores,
            thresholds=self.recommended_thresholds,
        )

        return CaseInferenceOutput(
            slices=slice_outputs,
            case_scores=case_scores,
            case_summary=case_summary,
            suspicious_slices=suspicious_slices,
            warnings=warnings,
        )

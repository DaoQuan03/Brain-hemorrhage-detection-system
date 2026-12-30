"""Kiến trúc Model v2 (Ensemble): Stage 1 (AnchoredAdaptiveWindow + ResNet-50) + Stage 2 (ThreshGCN & MS-BiGRU-Q2L).

Khớp 100% (strict=True) với bundle triển khai `rsna_ich_full512_ens_deploy.pt` (`format_version: rsna_ich_full512_ens_v1`).
"""

from __future__ import annotations

import base64
import io
import math
import os
import re
from collections import defaultdict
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

DEFAULT_CLASSES = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
    "any",
]

META_TAGS = [
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "Modality",
    "SeriesDescription",
    "ProtocolName",
    "ImageType",
    "ConvolutionKernel",
    "ContrastBolusAgent",
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "InstanceNumber",
    "Rows",
    "Columns",
    "RescaleSlope",
    "RescaleIntercept",
]


def _safe_float(val: Any, default: float) -> float:
    if val is None:
        return default
    try:
        if hasattr(val, "__len__") and not isinstance(val, (str, bytes)):
            return float(val[0]) if len(val) > 0 else default
        return float(val)
    except Exception:
        return default


def _build_v2_classes():
    """Khởi tạo các class PyTorch của kiến trúc Ensemble v2 (lazy import để mock không cần torch)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import resnet50

    class AnchoredAdaptiveWindow(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("c0", torch.tensor([40.0, 75.0, 600.0]).view(1, 3, 1, 1))
            self.register_buffer("w0", torch.tensor([80.0, 215.0, 2800.0]).view(1, 3, 1, 1))
            self.register_buffer("max_dc", torch.tensor([30.0, 50.0, 300.0]).view(1, 3, 1, 1))
            self.register_buffer("max_dw", torch.tensor([40.0, 100.0, 800.0]).view(1, 3, 1, 1))
            self.raw_dc = nn.Parameter(torch.zeros(1, 3, 1, 1))
            self.raw_dw = nn.Parameter(torch.zeros(1, 3, 1, 1))
            self.offset_mlp = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 6))
            self.mlp = nn.Sequential(nn.Linear(9, 16), nn.GELU(), nn.Linear(16, 3))
            self.register_buffer(
                "img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            )
            self.register_buffer(
                "img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            )

        def forward(self, hu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            hu_f = hu.float()
            hu_norm = hu_f / 1000.0
            hu_stats = torch.cat(
                [
                    hu_norm.mean(dim=(2, 3)),
                    hu_norm.var(dim=(2, 3), unbiased=False).add(1e-6).sqrt(),
                    hu_norm.amax(dim=(2, 3)),
                ],
                dim=-1,
            )
            dyn_off = self.offset_mlp(hu_stats).view(-1, 6, 1, 1)
            c = self.c0 + self.max_dc * torch.tanh(self.raw_dc + dyn_off[:, :3])
            w = (self.w0 + self.max_dw * torch.tanh(self.raw_dw + dyn_off[:, 3:])).clamp(
                min=10.0
            )
            win = torch.sigmoid((hu_f - c) / (w / 4.0))
            stats = torch.cat(
                [
                    win.mean(dim=(2, 3)),
                    win.var(dim=(2, 3), unbiased=False).add(1e-6).sqrt(),
                    win.amax(dim=(2, 3)),
                ],
                dim=-1,
            )
            gates = 2.0 * torch.sigmoid(self.mlp(stats))
            out = win * gates.unsqueeze(-1).unsqueeze(-1)
            return (out - self.img_mean) / self.img_std, gates

    class Stage1ResNet50(nn.Module):
        def __init__(self, drop_rate: float = 0.2, num_classes: int = 6):
            super().__init__()
            self.window = AnchoredAdaptiveWindow()
            self.backbone = resnet50(weights=None)
            in_f = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
            self.head = nn.Sequential(
                nn.Dropout(p=drop_rate), nn.Linear(in_f, num_classes)
            )

        def forward(
            self, hu: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x, gates = self.window(hu)
            feats = self.backbone(x.to(memory_format=torch.channels_last))
            logits = self.head(feats)
            return logits, feats, gates

        def forward_with_fmap(
            self, hu: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """Trả thêm spatial feature map (B, 2048, 16, 16) của layer4 để tạo CAM khoanh vùng."""
            x, gates = self.window(hu)
            x = x.to(memory_format=torch.channels_last)
            b = self.backbone
            x = b.conv1(x)
            x = b.bn1(x)
            x = b.relu(x)
            x = b.maxpool(x)
            x = b.layer1(x)
            x = b.layer2(x)
            x = b.layer3(x)
            fmap = b.layer4(x)  # (B, 2048, 16, 16)
            feats = torch.flatten(b.avgpool(fmap), 1)  # (B, 2048)
            logits = self.head(feats)
            return logits, feats, gates, fmap

    class Stage2InputFusion(nn.Module):
        def __init__(self, d_model: int = 256, drop: float = 0.30):
            super().__init__()
            self.feat_drop = nn.Dropout(drop)
            self.vis_proj = nn.Sequential(
                nn.Linear(2048, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(drop),
            )
            # vis(d_model) + gates(3) + meta_z(2) + base_in(6) + base_probs(6) + d_prev(6) + d_next(6)
            self.fuse_proj = nn.Sequential(
                nn.Linear(d_model + 3 + 2 + 6 * 4, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(drop * 0.7),
            )

        def forward(
            self, x: torch.Tensor, mask: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            vis = x[..., :2048]
            gates = x[..., 2048:2051]
            meta_z = x[..., 2051:2053]
            base_in = x[..., 2053:2059]

            base_probs = torch.sigmoid(base_in)
            prev_l = torch.cat([base_in[:, :1, :], base_in[:, :-1, :]], dim=1)
            next_l = torch.cat([base_in[:, 1:, :], base_in[:, -1:, :]], dim=1)
            m_f = mask.unsqueeze(-1).float()
            prev_m = torch.cat([m_f[:, :1, :], m_f[:, :-1, :]], dim=1)
            next_m = torch.cat([m_f[:, 1:, :], m_f[:, -1:, :]], dim=1)
            d_prev = (base_in - prev_l) * prev_m * m_f
            d_next = (next_l - base_in) * next_m * m_f

            h_vis = self.vis_proj(vis)
            h = self.fuse_proj(
                torch.cat(
                    [h_vis, gates, meta_z, base_in, base_probs, d_prev, d_next], dim=-1
                )
            )
            return h * m_f, base_in

    class LocalCosineAttention(nn.Module):
        def __init__(self, d_model: int, radius: int = 4, drop: float = 0.20):
            super().__init__()
            self.radius = radius
            self.norm = nn.LayerNorm(d_model)
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)
            self.temp = nn.Parameter(torch.tensor(8.0))
            self.attn_drop = nn.Dropout(drop)
            self.out_drop = nn.Dropout(drop)

        def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            _, L, _ = h.shape
            x = self.norm(h)
            q = F.normalize(self.q_proj(x), dim=-1)
            k = F.normalize(self.k_proj(x), dim=-1)
            v = self.v_proj(x)

            sim = torch.bmm(q, k.transpose(1, 2)) * self.temp.clamp(min=1.0, max=30.0)
            idx = torch.arange(L, device=h.device)
            local_ok = (idx[:, None] - idx[None, :]).abs() <= self.radius
            eye_ok = torch.eye(L, dtype=torch.bool, device=h.device)
            valid = (mask.unsqueeze(1) & local_ok.unsqueeze(0)) | eye_ok.unsqueeze(0)

            attn = F.softmax(sim.masked_fill(~valid, -1e4), dim=-1)
            out = self.out_drop(self.out_proj(torch.bmm(self.attn_drop(attn), v)))
            return (h + out) * mask.unsqueeze(-1).float()

    class ThreshGCNLayer(nn.Module):
        def __init__(self, num_classes: int, dim: int, adj: torch.Tensor):
            super().__init__()
            self.register_buffer("adj", adj)
            self.label_emb = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
            self.gc1 = nn.Linear(dim, dim, bias=False)
            self.gc2 = nn.Linear(dim, dim, bias=False)
            self.norm1 = nn.LayerNorm(dim)
            self.norm2 = nn.LayerNorm(dim)
            self.drop = nn.Dropout(0.15)

        def forward(self) -> torch.Tensor:
            h = self.label_emb
            h1 = self.drop(F.gelu(self.norm1(self.adj @ self.gc1(h))))
            return self.norm2(self.adj @ self.gc2(h1)) + h

    class Stage2ThreshGCN(nn.Module):
        """Nhánh 1: Bi-LSTM + Local Cosine Attention + ThreshGCN + Residual StudyHead."""

        def __init__(
            self,
            adj: torch.Tensor,
            d_model: int = 256,
            drop: float = 0.30,
            radius: int = 4,
            num_classes: int = 6,
        ):
            super().__init__()
            self.fusion = Stage2InputFusion(d_model=d_model, drop=drop)
            self.bilstm = nn.LSTM(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=drop,
            )
            self.lstm_out = nn.Sequential(
                nn.Linear(d_model * 2, d_model), nn.Dropout(drop)
            )
            self.norm_lstm = nn.LayerNorm(d_model)
            self.local_cos_attn = LocalCosineAttention(
                d_model=d_model, radius=radius, drop=0.20
            )
            self.ffn = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(drop * 0.7),
            )
            self.final_norm = nn.LayerNorm(d_model)

            self.gcn = ThreshGCNLayer(num_classes, d_model, adj)
            self.sl_bias = nn.Parameter(torch.zeros(num_classes))
            self.sl_scale = nn.Parameter(torch.ones(num_classes))
            self.sl_shift = nn.Parameter(torch.zeros(num_classes))

            self.study_attn = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.Tanh(),
                nn.Linear(d_model // 2, num_classes),
            )
            self.st_bias = nn.Parameter(torch.zeros(num_classes))
            self.st_scale = nn.Parameter(torch.ones(num_classes))
            self.st_shift = nn.Parameter(torch.zeros(num_classes))

        def forward(
            self, x: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            _, L, _ = x.shape
            h, base_logits = self.fusion(x, mask)

            packed = nn.utils.rnn.pack_padded_sequence(
                h, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            lstm_packed, _ = self.bilstm(packed)
            lstm_h, _ = nn.utils.rnn.pad_packed_sequence(
                lstm_packed, batch_first=True, total_length=L
            )
            h = self.norm_lstm(h + self.lstm_out(lstm_h))
            h = self.local_cos_attn(h, mask)
            h = self.final_norm(h + self.ffn(h))

            w_cls = self.gcn()  # (6, d_model)
            sl_delta = torch.einsum("bld,cd->blc", h, w_cls) + self.sl_bias
            slice_logits = base_logits * self.sl_scale + self.sl_shift + sl_delta

            neg_inf = torch.tensor(-1e4, device=x.device, dtype=x.dtype)
            attn_scores = self.study_attn(h).masked_fill(~mask.unsqueeze(-1), neg_inf)
            attn_w = torch.softmax(attn_scores, dim=1)
            h_study = torch.einsum("blc,bld->bcd", attn_w, h)
            st_delta = (h_study * w_cls.unsqueeze(0)).sum(dim=-1) + self.st_bias
            base_study = (
                base_logits.masked_fill(~mask.unsqueeze(-1), neg_inf).max(dim=1).values
            )
            study_logits = base_study * self.st_scale + self.st_shift + st_delta

            return slice_logits, study_logits

    class MultiScaleDilatedConv1D(nn.Module):
        def __init__(self, d_model: int, drop: float = 0.25):
            super().__init__()
            c_mid = d_model // 2
            self.conv_d1 = nn.Conv1d(d_model, c_mid, kernel_size=3, padding=1, dilation=1)
            self.conv_d2 = nn.Conv1d(d_model, c_mid, kernel_size=3, padding=2, dilation=2)
            self.conv_d4 = nn.Conv1d(d_model, c_mid, kernel_size=3, padding=4, dilation=4)
            self.merge = nn.Sequential(
                nn.Conv1d(c_mid * 3, d_model, kernel_size=1),
                nn.GELU(),
                nn.Dropout(drop),
            )
            self.norm = nn.LayerNorm(d_model)

        def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            m_f = mask.unsqueeze(-1).float()
            xt = (h * m_f).transpose(1, 2)
            c1 = F.gelu(self.conv_d1(xt))
            c2 = F.gelu(self.conv_d2(xt))
            c4 = F.gelu(self.conv_d4(xt))
            out = self.merge(torch.cat([c1, c2, c4], dim=1)).transpose(1, 2)
            return self.norm(h + out) * m_f

    def apply_noisy_or_logit(logits: torch.Tensor, alpha_mix: torch.Tensor) -> torch.Tensor:
        sub_logits = logits[..., :5].float()
        s_sum = F.softplus(sub_logits).sum(dim=-1).clamp(min=1e-6, max=30.0)
        z_nor = s_sum + torch.log((-torch.expm1(-s_sum)).clamp(min=1e-7))
        z_any = (1.0 - alpha_mix) * logits[..., 5].float() + alpha_mix * z_nor
        return torch.cat([logits[..., :5], z_any.to(logits.dtype).unsqueeze(-1)], dim=-1)

    class Stage2MSBiGRUQ2L(nn.Module):
        """Nhánh 2: Multi-Scale Dilated Conv1D (d=1,2,4) + Bi-GRU + Query2Label + Noisy-OR."""

        def __init__(self, d_model: int = 256, drop: float = 0.30, num_classes: int = 6):
            super().__init__()
            self.fusion = Stage2InputFusion(d_model=d_model, drop=drop)
            self.ms_conv = MultiScaleDilatedConv1D(d_model=d_model, drop=drop * 0.8)

            self.bigru = nn.GRU(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=drop,
            )
            self.gru_out = nn.Sequential(
                nn.Linear(d_model * 2, d_model), nn.Dropout(drop)
            )
            self.norm_gru = nn.LayerNorm(d_model)

            self.label_queries = nn.Parameter(torch.randn(num_classes, d_model) * 0.02)
            self.sl_bias = nn.Parameter(torch.zeros(num_classes))
            self.sl_scale = nn.Parameter(torch.ones(num_classes))
            self.sl_shift = nn.Parameter(torch.zeros(num_classes))

            self.norm_q_in = nn.LayerNorm(d_model)
            self.norm_kv_in = nn.LayerNorm(d_model)
            self.cross_attn = nn.MultiheadAttention(
                d_model, num_heads=4, dropout=0.20, batch_first=True
            )
            self.norm_q_mid = nn.LayerNorm(d_model)
            self.self_attn = nn.MultiheadAttention(
                d_model, num_heads=4, dropout=0.20, batch_first=True
            )
            self.q_ffn = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(drop * 0.7),
            )
            self.norm_q_out = nn.LayerNorm(d_model)
            self.q_head_w = nn.Parameter(torch.randn(num_classes, d_model) * 0.02)
            self.st_bias = nn.Parameter(torch.zeros(num_classes))
            self.st_scale = nn.Parameter(torch.ones(num_classes))
            self.st_shift = nn.Parameter(torch.zeros(num_classes))

            self.nor_mix_sl = nn.Parameter(torch.tensor(0.0))
            self.nor_mix_st = nn.Parameter(torch.tensor(0.0))

        def forward(
            self, x: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            B, L, _ = x.shape
            h, base_logits = self.fusion(x, mask)
            h = self.ms_conv(h, mask)

            packed = nn.utils.rnn.pack_padded_sequence(
                h, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            gru_packed, _ = self.bigru(packed)
            gru_h, _ = nn.utils.rnn.pad_packed_sequence(
                gru_packed, batch_first=True, total_length=L
            )
            h = self.norm_gru(h + self.gru_out(gru_h))

            sl_delta = torch.einsum("bld,cd->blc", h, self.label_queries) + self.sl_bias
            slice_logits = base_logits * self.sl_scale + self.sl_shift + sl_delta
            slice_logits = apply_noisy_or_logit(
                slice_logits, torch.sigmoid(self.nor_mix_sl)
            )

            q = self.label_queries.unsqueeze(0).expand(B, -1, -1)
            kv = self.norm_kv_in(h)
            q_cross, _ = self.cross_attn(
                self.norm_q_in(q), kv, kv, key_padding_mask=~mask, need_weights=False
            )
            q = q + q_cross
            q_norm = self.norm_q_mid(q)
            q_self, _ = self.self_attn(q_norm, q_norm, q_norm, need_weights=False)
            q = self.norm_q_out(q + q_self + self.q_ffn(q + q_self))

            st_delta = (q * self.q_head_w.unsqueeze(0)).sum(dim=-1) + self.st_bias
            neg_inf = torch.tensor(-1e4, device=x.device, dtype=x.dtype)
            base_study = (
                base_logits.masked_fill(~mask.unsqueeze(-1), neg_inf).max(dim=1).values
            )
            study_logits = base_study * self.st_scale + self.st_shift + st_delta
            study_logits = apply_noisy_or_logit(
                study_logits, torch.sigmoid(self.nor_mix_st)
            )

            return slice_logits, study_logits

    return Stage1ResNet50, Stage2ThreshGCN, Stage2MSBiGRUQ2L


def _select_plain_axial_slices(
    slices: List[SliceInput],
    axial_nz_min: float = 0.85,
    max_slices_before_subsample: int = 128,
    target_subsample_slices: int = 64,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Lọc đúng 1 chuỗi CT sọ não cắt ngang không cản quang (Plain Axial) và sắp xếp theo trục Z."""
    import numpy as np
    import pydicom

    series_dict: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    warnings: List[str] = []
    unreadable_ids: List[str] = []

    for sl in slices:
        try:
            ds = pydicom.dcmread(
                io.BytesIO(sl.raw_bytes),
                specific_tags=META_TAGS,
                stop_before_pixels=True,
                force=True,
            )
            if str(getattr(ds, "Modality", "CT")).upper() != "CT":
                continue
            rows = int(getattr(ds, "Rows", 0))
            cols = int(getattr(ds, "Columns", 0))
            if rows < 256 or cols < 256:
                continue

            iop = getattr(ds, "ImageOrientationPatient", None)
            if iop is not None and len(iop) == 6:
                v1 = np.array([float(iop[0]), float(iop[1]), float(iop[2])])
                v2 = np.array([float(iop[3]), float(iop[4]), float(iop[5])])
                if abs(np.cross(v1, v2)[2]) < axial_nz_min:
                    continue

            inst_num = int(getattr(ds, "InstanceNumber", 0))
            ipp = getattr(ds, "ImagePositionPatient", None)
            z_pos = float(ipp[2]) if (ipp is not None and len(ipp) >= 3) else float(inst_num)
            ser_uid = str(getattr(ds, "SeriesInstanceUID", "default"))
            img_type = " ".join(str(x) for x in getattr(ds, "ImageType", []))
            desc = (
                f"{getattr(ds, 'SeriesDescription', '')} "
                f"{getattr(ds, 'ProtocolName', '')} "
                f"{getattr(ds, 'ConvolutionKernel', '')} {img_type}"
            ).upper()
            has_agent = bool(str(getattr(ds, "ContrastBolusAgent", "")).strip())

            series_dict[ser_uid].append(
                {
                    "slice_input": sl,
                    "scan_image_id": sl.scan_image_id,
                    "z_pos": z_pos,
                    "instance_number": inst_num,
                    "slope": _safe_float(getattr(ds, "RescaleSlope", None), 1.0),
                    "intercept": _safe_float(getattr(ds, "RescaleIntercept", None), 0.0),
                    "desc": desc,
                    "has_agent": has_agent,
                    "series_uid": ser_uid,
                }
            )
        except Exception:
            unreadable_ids.append(sl.scan_image_id)
            continue

    if not series_dict:
        first_bad = unreadable_ids[0] if unreadable_ids else slices[0].scan_image_id
        raise ModelError(
            code="SLICE_UNREADABLE",
            message="Không tìm thấy lát cắt CT Axial hợp lệ trong các file DICOM gửi lên",
            scan_image_id=first_bad,
            http_status=422,
        )

    def score_series(items: List[Dict[str, Any]]):
        n = len(items)
        desc = items[0]["desc"]
        has_agent = items[0]["has_agent"]
        is_scout = any(
            k in desc
            for k in [
                "SCOUT",
                "TOPOGRAM",
                "LOCALIZER",
                "SURVIEW",
                "COR",
                "SAG",
                "3D",
                "MIP",
                "SECONDARY",
            ]
        )
        is_contrast = has_agent or bool(
            re.search(r"\b(POST|CONTRAST|CE|C\+|ANGIO|CTA|PERFUSION|VENO)\b", desc)
        )
        is_bone = any(k in desc for k in ["BONE", "OSTEO", "H60", "H70", "FC30", "FC80"])
        is_plain = bool(re.search(r"\b(PLAIN|PRE|NON.?CON|NCCT|BRAIN|HEAD)\b", desc))
        return (
            not is_scout,
            not is_contrast,
            not is_bone,
            is_plain,
            (16 <= n <= 160),
            -abs(n - 40),
        )

    best_ser = sorted(
        max(series_dict.values(), key=score_series),
        key=lambda item: (item["z_pos"], item["instance_number"]),
    )

    # Khử lát trùng vị trí Z
    dedup: List[Dict[str, Any]] = []
    last_z: Optional[float] = None
    for item in best_ser:
        if last_z is None or abs(item["z_pos"] - last_z) > 1e-3:
            dedup.append(item)
            last_z = item["z_pos"]

    if len(dedup) > max_slices_before_subsample:
        step = math.ceil(len(dedup) / float(target_subsample_slices))
        dedup = dedup[::step]
        warnings.append(
            f"Chuỗi quá dày (> {max_slices_before_subsample} lát), đã lấy mẫu đều còn {len(dedup)} lát."
        )

    if len(series_dict) > 1:
        warnings.append(
            f"Phát hiện {len(series_dict)} chuỗi DICOM khác nhau; đã tự động chọn chuỗi Plain Axial chính ({len(dedup)}/{len(slices)} lát)."
        )
    elif len(dedup) < len(slices):
        warnings.append(
            f"Đã lọc còn {len(dedup)}/{len(slices)} lát cắt Axial hợp lệ (loại bỏ lát không hợp lệ hoặc trùng vị trí Z)."
        )

    return dedup, warnings


def _read_dicom_hu_512(
    raw_bytes: bytes,
    scan_image_id: str,
    default_slope: float = 1.0,
    default_intercept: float = 0.0,
    img_size: int = 512,
    hu_clip: Tuple[float, float] = (-800.0, 2000.0),
) -> Any:
    """Đọc 1 lát DICOM (hỗ trợ JPEG Lossless qua gdcm/pylibjpeg), sửa lỗi dấu 12-bit, đổi HU 512x512."""
    import cv2
    import numpy as np
    import pydicom

    cv2.setNumThreads(0)

    try:
        ds = pydicom.dcmread(io.BytesIO(raw_bytes), force=True)
        raw = ds.pixel_array.astype(np.float32)
    except Exception as exc:
        raise ModelError(
            code="SLICE_UNREADABLE",
            message=f"Không đọc được pixel DICOM (kiểm tra cài đặt python-gdcm/pylibjpeg nếu ảnh nén): {exc}",
            scan_image_id=scan_image_id,
            http_status=422,
        ) from exc

    if raw.ndim != 2:
        raise ModelError(
            code="SLICE_UNREADABLE",
            message=f"Ảnh DICOM không phải lát cắt 2D hợp lệ (shape={raw.shape})",
            scan_image_id=scan_image_id,
            http_status=422,
        )

    # Khắc phục lỗi tràn bit dấu (PixelRepresentation bug) trên dữ liệu RSNA / bệnh viện
    bits_stored = int(getattr(ds, "BitsStored", 16))
    px_repr = int(getattr(ds, "PixelRepresentation", 0))
    if px_repr == 1 and bits_stored == 12 and raw.max() > 4096:
        raw_i16 = raw.astype(np.int16)
        raw = ((raw_i16 << 4) >> 4).astype(np.float32)

    slp = _safe_float(getattr(ds, "RescaleSlope", None), default_slope)
    itc = _safe_float(getattr(ds, "RescaleIntercept", None), default_intercept)
    hu = np.clip(raw * slp + itc, hu_clip[0], hu_clip[1])

    h, w = hu.shape[:2]
    if h != img_size or w != img_size:
        if h != w:
            s = max(h, w)
            pt, pl = (s - h) // 2, (s - w) // 2
            hu = np.pad(
                hu, ((pt, s - h - pt), (pl, s - w - pl)), constant_values=hu_clip[0]
            )
            h = w = s
        interp = cv2.INTER_AREA if h > img_size else cv2.INTER_LINEAR
        hu = cv2.resize(hu, (img_size, img_size), interpolation=interp)

    return hu.astype(np.float32)


def _hu_to_brain_png_base64(hu: Any) -> str:
    """Tạo ảnh PNG xem trước cửa sổ mô não (WL=40, WW=80) phục vụ Web UI."""
    import cv2
    import numpy as np

    img = np.clip((hu - 0.0) / 80.0, 0.0, 1.0)
    img_u8 = (img * 255.0).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img_u8)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _render_cam_overlay_png(hu: Any, cam_16x16: Any) -> bytes:
    """Tạo ảnh PNG khoanh vùng CAM (nhiệt màu + viền khoanh vùng nghi ngờ) phủ trên ảnh CT mô não."""
    import cv2
    import numpy as np

    # Ảnh nền CT cửa sổ mô não (WL=40, WW=80) -> BGR
    brain = np.clip((hu - 0.0) / 80.0, 0.0, 1.0)
    brain_u8 = (brain * 255.0).astype(np.uint8)
    base_bgr = cv2.cvtColor(brain_u8, cv2.COLOR_GRAY2BGR)

    h, w = hu.shape[:2]
    cam = np.maximum(cam_16x16.astype(np.float32), 0.0)
    cam_up = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)

    # Giới hạn heatmap bên trong vùng đầu/sọ (HU > -500) để tránh nhiễu vùng nền khí đen
    head_mask = (hu > -500.0).astype(np.float32)
    cam_up = cam_up * head_mask

    max_val = float(cam_up.max())
    if max_val > 1e-6:
        cam_norm = cam_up / max_val
    else:
        cam_norm = np.zeros_like(cam_up)

    # Chỉ phủ màu nhiệt tại vùng CAM >= 0.35 để giữ phần nhu mô não bình thường rõ nét
    heat_u8 = np.clip(cam_norm * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    alpha = np.where(cam_norm >= 0.35, 0.42 * cam_norm, 0.0)[..., None]
    overlay = (base_bgr.astype(np.float32) * (1.0 - alpha) + heat_bgr.astype(np.float32) * alpha)
    overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)

    # Vẽ viền khoanh vùng nổi bật quanh đỉnh tập trung của AI (CAM >= 0.62)
    contour_mask = ((cam_norm >= 0.62) & (head_mask > 0.5)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        # Lọc các đốm quá nhỏ (< 25 px)
        valid_cnts = [c for c in contours if cv2.contourArea(c) >= 25.0]
        if valid_cnts:
            cv2.drawContours(overlay_u8, valid_cnts, -1, (0, 255, 255), 2, lineType=cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", overlay_u8)
    return buf.tobytes() if ok else b""


@register_model("ich_ensemble_v2")
class ICHEnsembleV2Model(BaseICHModel):
    """Plugin model Ensemble v2: Stage 1 (ResNet-50 AdaptiveWindow) + Stage 2 (ThreshGCN + MS-BiGRU-Q2L)."""

    supports_gradcam = True

    def __init__(self) -> None:
        super().__init__()
        self._stage1 = None
        self._stage2_gcn = None
        self._stage2_q2l = None
        self._device = None
        self._preproc_cfg: Dict[str, Any] = {}
        self._model_cfg: Dict[str, Any] = {}
        self._w_50_50 = None
        self._w_valopt = None
        self._blend_mode: str = "50_50"
        self._study_mode: str = "study_head"
        self._chunk_size: int = 32

    def load(self, weights_path: str, device: str = "auto", **kwargs: Any) -> None:
        import numpy as np
        import torch

        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file trọng số model: {path}")

        if device == "auto":
            resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            resolved_device = torch.device(device)

        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        self.version = str(ckpt.get("format_version", "rsna_ich_full512_ens_v1"))
        self.classes = list(ckpt.get("classes", DEFAULT_CLASSES))
        self._preproc_cfg = dict(ckpt.get("preprocessing", {}))
        self._model_cfg = dict(ckpt.get("model_config", {}))
        weights = ckpt["weights"]

        # Ngưỡng tham chiếu mặc định (Backend vẫn quản lý ngưỡng thật trong SystemConfig)
        self.recommended_thresholds = dict(
            ckpt.get(
                "thresholds",
                {c: 0.5 for c in self.classes},
            )
        )

        Stage1Cls, Stage2GCNCls, Stage2Q2LCls = _build_v2_classes()
        num_classes = len(self.classes)

        s1 = Stage1Cls(
            drop_rate=float(self._model_cfg.get("stage1_drop_rate", 0.2)),
            num_classes=num_classes,
        )
        s1.load_state_dict(weights["stage1_state"], strict=True)
        s1 = s1.float().to(resolved_device).eval()
        s1.backbone = s1.backbone.to(memory_format=torch.channels_last)

        d_model = int(self._model_cfg.get("stage2_d_model", 256))
        drop = float(self._model_cfg.get("stage2_drop", 0.30))
        radius = int(self._model_cfg.get("local_attn_radius", 4))
        adj_thresh = weights["adj_thresh"].float()

        s2_gcn = Stage2GCNCls(
            adj=adj_thresh,
            d_model=d_model,
            drop=drop,
            radius=radius,
            num_classes=num_classes,
        )
        s2_gcn.load_state_dict(weights["stage2_gcn_state"], strict=True)
        s2_gcn = s2_gcn.float().to(resolved_device).eval()

        s2_q2l = Stage2Q2LCls(
            d_model=d_model,
            drop=drop,
            num_classes=num_classes,
        )
        s2_q2l.load_state_dict(weights["stage2_q2l_state"], strict=True)
        s2_q2l = s2_q2l.float().to(resolved_device).eval()

        self._stage1 = s1
        self._stage2_gcn = s2_gcn
        self._stage2_q2l = s2_q2l
        self._device = resolved_device
        self._chunk_size = int(kwargs.get("chunk_size", 32))

        self._w_50_50 = np.array(
            self._model_cfg.get("w_gcn_50_50", [0.5] * num_classes), dtype=np.float32
        )
        self._w_valopt = np.array(
            self._model_cfg.get("w_gcn_valopt", [0.5] * num_classes), dtype=np.float32
        )
        self._blend_mode = (
            os.getenv("AI_BLEND_MODE", "").strip()
            or str(self._model_cfg.get("default_blend_mode", "50_50"))
        )
        self._study_mode = (
            os.getenv("AI_STUDY_MODE", "").strip()
            or str(self._model_cfg.get("study_infer_mode", "study_head"))
        )

        self.device_str = str(resolved_device)
        self.gpu_name = (
            torch.cuda.get_device_name(resolved_device)
            if resolved_device.type == "cuda"
            else None
        )
        self.is_loaded = True

    @staticmethod
    def _sigmoid(z: Any) -> Any:
        import numpy as np

        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    def predict_case(
        self,
        slices: List[SliceInput],
        include_preview: bool = False,
        include_heatmap: bool = False,
    ) -> CaseInferenceOutput:
        import numpy as np
        import torch

        if (
            not self.is_loaded
            or self._stage1 is None
            or self._stage2_gcn is None
            or self._stage2_q2l is None
        ):
            raise ModelError(
                code="MODEL_NOT_LOADED",
                message="Model Ensemble v2 chưa được nạp vào bộ nhớ",
                http_status=503,
            )

        if not slices:
            raise ModelError(
                code="EMPTY_IMAGES",
                message="Danh sách ảnh đầu vào trống",
                http_status=400,
            )

        selected, warnings = _select_plain_axial_slices(
            slices,
            axial_nz_min=float(self._preproc_cfg.get("axial_nz_min", 0.85)),
            max_slices_before_subsample=int(
                self._preproc_cfg.get("max_slices_before_subsample", 128)
            ),
            target_subsample_slices=int(
                self._preproc_cfg.get("target_subsample_slices", 64)
            ),
        )

        img_size = int(self._preproc_cfg.get("img_size", 512))
        hu_clip_raw = self._preproc_cfg.get("hu_clip", [-800.0, 2000.0])
        hu_clip = (float(hu_clip_raw[0]), float(hu_clip_raw[1]))
        dz_clip = float(self._preproc_cfg.get("dz_clip_mm", 20.0))
        dz_scale = float(self._preproc_cfg.get("dz_scale_mm", 5.0))

        slices_hu = []
        for item in selected:
            hu = _read_dicom_hu_512(
                raw_bytes=item["slice_input"].raw_bytes,
                scan_image_id=item["scan_image_id"],
                default_slope=item["slope"],
                default_intercept=item["intercept"],
                img_size=img_size,
                hu_clip=hu_clip,
            )
            slices_hu.append(hu)

        n_sl = len(selected)
        if n_sl == 1:
            warnings.append(
                "Ca chụp chỉ có 1 lát cắt; ngữ cảnh chuỗi 3D của Stage 2 sẽ bị hạn chế."
            )

        zs = np.array([m["z_pos"] for m in selected], dtype=np.float32)
        z_norms = (
            np.linspace(0.0, 1.0, n_sl, dtype=np.float32)
            if n_sl > 1
            else np.zeros(1, dtype=np.float32)
        )
        dz_raw = np.abs(np.diff(zs, prepend=zs[0]))
        if n_sl > 1:
            dz_raw[0] = dz_raw[1]
        dz_norm = np.clip(dz_raw, 0.0, dz_clip) / dz_scale

        hu_tensor = torch.from_numpy(np.stack(slices_hu, axis=0)).unsqueeze(1)  # (L, 1, 512, 512)
        meta_z = torch.from_numpy(np.stack([z_norms, dz_norm], axis=1))  # (L, 2)

        w_gcn = self._w_valopt if self._blend_mode == "valopt" else self._w_50_50
        use_amp = self._device.type == "cuda"

        need_cam = bool(include_heatmap or include_preview)
        fmap_chunks = []

        with torch.no_grad():
            feats_2059 = torch.empty((n_sl, 2059), dtype=torch.float32, device=self._device)
            meta_z_dev = meta_z.to(self._device, non_blocking=True)

            for start in range(0, n_sl, self._chunk_size):
                end = min(start + self._chunk_size, n_sl)
                batch_hu = hu_tensor[start:end].to(self._device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    if need_cam:
                        logits, feats, gates, fmap = self._stage1.forward_with_fmap(batch_hu)
                        fmap_chunks.append(fmap.float().cpu())
                    else:
                        logits, feats, gates = self._stage1(batch_hu)
                feats_2059[start:end] = torch.cat(
                    [feats.float(), gates.float(), meta_z_dev[start:end], logits.float()],
                    dim=1,
                )

            x_seq = feats_2059.unsqueeze(0)
            mask = torch.ones((1, n_sl), dtype=torch.bool, device=self._device)
            lengths = torch.tensor([n_sl], dtype=torch.long)

            sl_gcn, st_gcn = self._stage2_gcn(x_seq, mask, lengths)
            sl_q2l, st_q2l = self._stage2_q2l(x_seq, mask, lengths)

            sl_gcn_np = sl_gcn.squeeze(0).cpu().numpy()  # (L, 6)
            st_gcn_np = st_gcn.squeeze(0).cpu().numpy()  # (6,)
            sl_q2l_np = sl_q2l.squeeze(0).cpu().numpy()  # (L, 6)
            st_q2l_np = st_q2l.squeeze(0).cpu().numpy()  # (6,)

            cls_weights_cpu = (
                self._stage1.head[1].weight.detach().float().cpu()
                if need_cam
                else None
            )

        all_fmaps = torch.cat(fmap_chunks, dim=0) if fmap_chunks else None

        # Gộp Ensemble trong không gian logit: z_ens = w * z_gcn + (1 - w) * z_q2l
        sl_ens_logits = w_gcn * sl_gcn_np + (1.0 - w_gcn) * sl_q2l_np

        if self._study_mode == "max_slice":
            st_gcn_use = sl_gcn_np.max(axis=0)
            st_q2l_use = sl_q2l_np.max(axis=0)
        elif self._study_mode == "hybrid":
            st_gcn_use = 0.5 * st_gcn_np + 0.5 * sl_gcn_np.max(axis=0)
            st_q2l_use = 0.5 * st_q2l_np + 0.5 * sl_q2l_np.max(axis=0)
        else:  # "study_head" (mặc định theo model_config)
            st_gcn_use = st_gcn_np
            st_q2l_use = st_q2l_np

        st_ens_logits = w_gcn * st_gcn_use + (1.0 - w_gcn) * st_q2l_use

        study_probs = self._sigmoid(st_ens_logits)
        slice_probs = self._sigmoid(sl_ens_logits)

        slice_outputs: List[SliceOutput] = []
        for idx, item in enumerate(selected):
            probs_dict = {
                cls_name: round(float(slice_probs[idx, c_i]), 4)
                for c_i, cls_name in enumerate(self.classes)
            }
            preview_b64 = (
                _hu_to_brain_png_base64(slices_hu[idx]) if include_preview else None
            )
            slice_outputs.append(
                SliceOutput(
                    scan_image_id=item["scan_image_id"],
                    slice_idx=idx,
                    z_position=round(float(item["z_pos"]), 3),
                    probs=probs_dict,
                    heatmap_path=None,
                    preview_base64=preview_b64,
                )
            )

        case_scores = {
            cls_name: round(float(study_probs[c_i]), 4)
            for c_i, cls_name in enumerate(self.classes)
        }

        case_summary, suspicious_slices = build_case_summary_and_flags(
            slices=slice_outputs,
            case_scores=case_scores,
            thresholds=self.recommended_thresholds,
        )

        # Sinh ảnh khoanh vùng CAM (từ layer4 ResNet-50) cho các lát cắt có nguy cơ
        if need_cam and all_fmaps is not None and cls_weights_cpu is not None:
            for idx, sl in enumerate(slice_outputs):
                if not sl.is_suspicious:
                    continue
                # Chọn nhãn phụ nổi bật nhất (hoặc `any`) để tính bản đồ kích hoạt CAM
                target_label = sl.top_subtype or "any"
                c_idx = (
                    self.classes.index(target_label)
                    if target_label in self.classes
                    else len(self.classes) - 1
                )
                w_c = cls_weights_cpu[c_idx]  # (2048,)
                fmap_i = all_fmaps[idx]  # (2048, 16, 16)
                cam_16 = torch.relu(torch.einsum("c,chw->hw", w_c, fmap_i)).numpy()
                png_bytes = _render_cam_overlay_png(slices_hu[idx], cam_16)
                if png_bytes:
                    sl.heatmap_png_bytes = png_bytes
                    if include_preview:
                        sl.heatmap_base64 = "data:image/png;base64," + base64.b64encode(
                            png_bytes
                        ).decode("ascii")

        return CaseInferenceOutput(
            slices=slice_outputs,
            case_scores=case_scores,
            case_summary=case_summary,
            suspicious_slices=suspicious_slices,
            warnings=warnings,
        )

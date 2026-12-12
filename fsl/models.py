"""
Models.

  build_backbone()  Swin feature extractor (timm, features_only, last stage, img_size=256)
  SS2DMamba         4-direction selective-scan Mamba over a 2-D feature map
  SwinMambaFSL      Swin -> concat(pre, post, |pre-post|) -> 1x1 conv -> SS2D Mamba -> GAP -> 256-d
  SiameseSwinFSL    baseline: Swin -> GAP -> concat(pre, post, |pre-post|) -> MLP -> 256-d
  SupervisedHead    Stage 1 classification head

Attribute names match the original classes exactly, so checkpoints written by
FSL_swinmamba.py / StageTwo.py / final.py load with load_state_dict().
"""
import math
import re
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ─────────────────────────────────────────────────────────────────────────────
# Backbone
# ─────────────────────────────────────────────────────────────────────────────
def _unwrap_state_dict(sd):
    if isinstance(sd, dict):
        for key in ("model", "state_dict", "model_state_dict", "model_state"):
            if key in sd:
                return sd[key]
    return sd


def _create_from_local(name, img_size, out_indices, ckpt):
    model = timm.create_model(name, pretrained=False, img_size=img_size,
                              features_only=True, out_indices=out_indices)
    print(f"  Loading local Swin weights: {ckpt}")
    sd = _unwrap_state_dict(torch.load(ckpt, map_location="cpu"))
    # features_only models name stages 'layers_N' instead of 'layers.N'
    remap = lambda k: re.sub(r'(?<![_\w])layers\.([0-9]+)\.', lambda m: f'layers_{m.group(1)}.', k)
    sd = {remap(k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"  Local weights loaded — missing: {len(missing)}, unexpected: {len(unexpected)}")
    if missing:
        print("  Missing keys (first 5):", missing[:5])
    return model


def _create_interpolated(name, img_size, out_indices, ckpt):
    """Fallback: load 224 weights and bilinearly resize mismatched 2-D tables (rel. pos. bias)."""
    print("  FALLBACK: loading pretrained weights and interpolating position-bias tables")
    target = timm.create_model(name, pretrained=False, img_size=img_size,
                               features_only=True, out_indices=out_indices)
    st_tgt = target.state_dict()
    if ckpt is not None:
        st_src = _unwrap_state_dict(torch.load(ckpt, map_location="cpu"))
    else:
        st_src = timm.create_model(name, pretrained=True, features_only=True,
                                   out_indices=out_indices).state_dict()
    new_state = {}
    for k, v_src in st_src.items():
        if k not in st_tgt:
            continue
        v_tgt = st_tgt[k]
        if v_src.shape == v_tgt.shape:
            new_state[k] = v_src
            continue
        if v_src.ndim == 2 and v_tgt.ndim == 2 and v_src.shape[1] == v_tgt.shape[1]:
            s_src, s_tgt, C = int(math.sqrt(v_src.shape[0])), int(math.sqrt(v_tgt.shape[0])), v_src.shape[1]
            try:
                v = v_src.reshape(s_src, s_src, C).permute(2, 0, 1).unsqueeze(0)
                v = F.interpolate(v, size=(s_tgt, s_tgt), mode='bilinear', align_corners=False)
                new_state[k] = v.squeeze(0).permute(1, 2, 0).reshape(-1, C).type(v_tgt.dtype)
                continue
            except Exception as e:
                warnings.warn(f"Failed to interpolate {k}: {e}")
        warnings.warn(f"Skipping key {k}: src {tuple(v_src.shape)} vs tgt {tuple(v_tgt.shape)}")
    merged = {**st_tgt, **new_state}
    missing, unexpected = target.load_state_dict(merged, strict=False)
    print(f"  Interpolated weights loaded — missing: {len(missing)}, unexpected: {len(unexpected)}")
    return target


def build_backbone(name, img_size=256, local_checkpoint=None, out_indices=(3,), pretrained=True):
    """Swin feature extractor at img_size. Uses local weights if given (offline HPC nodes),
    otherwise timm's pretrained weights; falls back to interpolation if that fails."""
    print(f"Building backbone {name} @ {img_size}px")
    try:
        if local_checkpoint:
            return _create_from_local(name, img_size, out_indices, local_checkpoint)
        return timm.create_model(name, pretrained=pretrained, img_size=img_size,
                                 features_only=True, out_indices=out_indices)
    except Exception as e:
        warnings.warn(f"Direct backbone creation failed: {e}")
        return _create_interpolated(name, img_size, out_indices, local_checkpoint)


def _last_feature_map(backbone, x, out_ch):
    feats = backbone(x)
    f = feats[-1] if isinstance(feats, (list, tuple)) else feats
    # timm Swin returns NHWC — convert to NCHW
    if f.ndim == 4 and f.shape[-1] == out_ch and f.shape[1] != out_ch:
        f = f.permute(0, 3, 1, 2).contiguous()
    return f


# ─────────────────────────────────────────────────────────────────────────────
# SS2D Mamba
# ─────────────────────────────────────────────────────────────────────────────
class SS2DMamba(nn.Module):
    """
    Mamba over 4 scan orders of a [B, C, H, W] map: row-major, row-major reversed,
    column-major, column-major reversed. Each output is restored to the original
    spatial order, then the four are averaged. One LayerNorm is shared by all four.
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dropout=0.0):
        super().__init__()
        from mamba_ssm import Mamba   # imported lazily so the baseline runs without mamba_ssm
        self.m1 = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.m2 = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.m3 = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.m4 = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        B, C, H, W = x.shape
        run = lambda m, seq: m(self.norm(seq))

        seq1 = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        out1 = run(self.m1, seq1).reshape(B, H, W, C).permute(0, 3, 1, 2)

        out2 = torch.flip(run(self.m2, torch.flip(seq1, dims=[1])), dims=[1])
        out2 = out2.reshape(B, H, W, C).permute(0, 3, 1, 2)

        seq3 = x.permute(0, 1, 3, 2).permute(0, 2, 3, 1).reshape(B, W * H, C)
        out3 = run(self.m3, seq3).reshape(B, W, H, C).permute(0, 3, 1, 2).permute(0, 1, 3, 2)

        out4 = torch.flip(run(self.m4, torch.flip(seq3, dims=[1])), dims=[1])
        out4 = out4.reshape(B, W, H, C).permute(0, 3, 1, 2).permute(0, 1, 3, 2)

        return self.dropout((out1 + out2 + out3 + out4) / 4.0)


# ─────────────────────────────────────────────────────────────────────────────
# FSL models
# ─────────────────────────────────────────────────────────────────────────────
class SwinMambaFSL(nn.Module):
    def __init__(self, backbone, embed_dim=256, num_classes=4,
                 d_state=32, d_conv=4, expand=2, mamba_dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.backbone_out_ch = backbone.feature_info.channels()[-1]
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(self.backbone_out_ch * 3, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )
        self.ss2d = SS2DMamba(embed_dim, d_state=d_state, d_conv=d_conv, expand=expand, dropout=mamba_dropout)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(embed_dim, num_classes)   # unused in FSL, kept for checkpoint compatibility

    def forward_embed(self, pre, post):
        f_pre = _last_feature_map(self.backbone, pre, self.backbone_out_ch)
        f_post = _last_feature_map(self.backbone, post, self.backbone_out_ch)
        fused = torch.cat([f_pre, f_post, torch.abs(f_pre - f_post)], dim=1)
        fused = self.ss2d(self.reduce_conv(fused))
        return self.gap(fused).flatten(1)

    def forward(self, pre, post):
        return self.classifier(self.forward_embed(pre, post))


class SiameseSwinFSL(nn.Module):
    def __init__(self, backbone, embed_dim=256, num_classes=4):
        super().__init__()
        self.backbone = backbone
        self.backbone_out_ch = backbone.feature_info.channels()[-1]
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.reduce = nn.Sequential(
            nn.Linear(self.backbone_out_ch * 3, 1024), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(1024, embed_dim), nn.ReLU(), nn.Dropout(0.2),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def _vec(self, x):
        return self.gap(_last_feature_map(self.backbone, x, self.backbone_out_ch)).flatten(1)

    def forward_embed(self, pre, post):
        v_pre, v_post = self._vec(pre), self._vec(post)
        return self.reduce(torch.cat([v_pre, v_post, torch.abs(v_pre - v_post)], dim=1))

    def forward(self, pre, post):
        return self.classifier(self.forward_embed(pre, post))


class SupervisedHead(nn.Module):
    """Stage 1 classification head on top of the 256-d embedding."""
    def __init__(self, embed_dim=256, num_classes=4):
        super().__init__()
        self.classifier = nn.Sequential(nn.Linear(embed_dim, 128), nn.ReLU(), nn.Dropout(0.3),
                                        nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(x)


def build_model(cfg, pretrained_backbone=True):
    backbone = build_backbone(cfg.backbone_name, cfg.img_size,
                              local_checkpoint=cfg.swin_checkpoint if pretrained_backbone else None,
                              pretrained=pretrained_backbone)
    if cfg.model == "swinmamba":
        return SwinMambaFSL(backbone, cfg.embed_dim, 4, cfg.mamba_d_state, cfg.mamba_d_conv,
                            cfg.mamba_expand, cfg.mamba_dropout)
    return SiameseSwinFSL(backbone, cfg.embed_dim, 4)


def load_weights(model, path, device):
    """Accepts a raw state_dict (Stage 1) or a dict with 'model_state' (Stage 2)."""
    # weights_only=False: the Stage 2 checkpoints also store numpy scalars (val F1 etc.)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    info = {}
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"])
        info = {k: v for k, v in ckpt.items() if k != "model_state"}
    else:
        model.load_state_dict(ckpt)
    return info

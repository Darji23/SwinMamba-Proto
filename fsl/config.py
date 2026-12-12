"""
All hyper-parameters and paths in one place.

Two presets:
  swinmamba : SwinMamba-Proto, the paper's model (Stage 1 from FSL_swinmamba.py + Stage 2 from StageTwo.py)
  baseline  : Siamese Swin-Tiny baseline (Exp 02, from final.py)

Every value below is copied from the original scripts. Where a value differs between
the two models it is overridden in BASELINE_OVERRIDES.
"""
import os
from dataclasses import dataclass, field, replace, asdict
from typing import List, Optional

CLASS_NAMES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
CLASS_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}

CODEBASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Offline Swin-Base weights used on the HPC for the reported runs. If this file does not
# exist (any other machine), timm downloads the same ImageNet weights instead.
_HPC_SWIN_BASE_CKPT = (
    "/home/019113471/.cache/huggingface/hub/models--timm--swin_base_patch4_window7_224.ms_in1k/"
    "snapshots/main/pytorch_model.bin"
)
_DEFAULT_SWIN_BASE_CKPT = os.environ.get("SWIN_CHECKPOINT") or (
    _HPC_SWIN_BASE_CKPT if os.path.exists(_HPC_SWIN_BASE_CKPT) else None
)


@dataclass
class Config:
    model: str = "swinmamba"                      # "swinmamba" | "baseline"
    seed: int = 42

    # ── Paths ────────────────────────────────────────────────────────────────
    # xbd_root holds master/{images,labels}, split_buildings/, split_buildings_256/
    # and the {train,val,test}_index.csv files.
    xbd_root: str = os.environ.get("XBD_ROOT", os.path.join(CODEBASE_DIR, "..", "xbd"))
    output_dir: str = os.environ.get("FSL_OUTPUT_DIR", os.path.join(CODEBASE_DIR, "outputs"))

    # ── Data prep ────────────────────────────────────────────────────────────
    crop_padding: int = 15                        # px added around each building bbox
    img_size: int = 256                           # pad-to-square, then bilinear resize
    split_train: float = 0.70                     # 70 / 15 / 15 stratified
    split_seed: int = 42

    # ── Loaders / augmentation ───────────────────────────────────────────────
    batch_size: int = 64
    num_workers: int = 16
    prefetch_factor: int = 4
    hflip_prob: float = 0.5
    vflip_prob: float = 0.1
    rotation_deg: float = 15
    brightness: float = 0.1
    contrast: float = 0.1

    # ── Model ────────────────────────────────────────────────────────────────
    backbone_name: str = "swin_base_patch4_window7_224"
    # Local Swin weights for offline nodes; None = let timm load pretrained weights.
    swin_checkpoint: Optional[str] = _DEFAULT_SWIN_BASE_CKPT
    embed_dim: int = 256                          # reduce_dim / embedding size
    mamba_d_state: int = 32
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    mamba_dropout: float = 0.1

    # ── Episodic sampling (Stage 2) ──────────────────────────────────────────
    n_way: int = 4
    k_shot: int = 15
    n_query: int = 10
    episodes_per_epoch: int = 200

    # ── Losses ───────────────────────────────────────────────────────────────
    supcon_temperature: float = 0.20
    lambda_supcon: float = 0.1
    lambda_proto_sep: float = 0.05                # 0 disables the prototype-separation term
    proto_sep_margin: float = 2.0

    # ── Stage 1: supervised pretraining ──────────────────────────────────────
    stage1_enabled: bool = True
    stage1_epochs: int = 20
    stage1_lr: float = 1e-4
    stage1_weight_decay: float = 1e-4
    stage1_patience: int = 8
    stage1_batch_size: int = 64
    stage1_grad_accum: int = 4                    # effective batch 256
    stage1_warmup_pct: float = 0.1
    stage1_focal_gammas: List[float] = field(default_factory=lambda: [1.0, 4.0, 3.0, 2.0])
    # Exactly the (rounded) values hard-coded in FSL_swinmamba.py; they equal the
    # inverse-frequency weights computed from train_index.csv.
    stage1_class_weights: List[float] = field(default_factory=lambda: [0.1339, 1.1369, 1.4014, 1.3278])

    # ── Stage 2: episodic FSL ────────────────────────────────────────────────
    max_epochs: int = 50
    patience: int = 8
    lr: float = 3e-5
    weight_decay: float = 5e-4
    eta_min: float = 1e-6
    grad_clip: float = 1.0

    # ── Prototypes ───────────────────────────────────────────────────────────
    proto_max_per_class: int = 5000
    proto_batch_size: int = 32
    proto_seed_per_epoch: bool = True             # seed = 42 + epoch during validation

    # ── Evaluation ───────────────────────────────────────────────────────────
    tsne_show_prototypes: bool = False

    # ── Derived paths ────────────────────────────────────────────────────────
    @property
    def master_dir(self):          return os.path.join(self.xbd_root, "master")
    @property
    def crops_dir(self):           return os.path.join(self.xbd_root, "split_buildings")
    @property
    def crops_256_dir(self):       return os.path.join(self.xbd_root, "split_buildings_256")
    @property
    def index_csv(self):           return os.path.join(self.xbd_root, "dataset_index.csv")
    @property
    def train_csv(self):           return os.path.join(self.xbd_root, "train_index.csv")
    @property
    def val_csv(self):             return os.path.join(self.xbd_root, "val_index.csv")
    @property
    def test_csv(self):            return os.path.join(self.xbd_root, "test_index.csv")
    @property
    def model_dir(self):           return os.path.join(self.output_dir, "models")
    @property
    def report_dir(self):          return os.path.join(self.output_dir, "reports")
    @property
    def analysis_dir(self):        return os.path.join(self.output_dir, "analysis")
    @property
    def splits_dir(self):          return os.path.join(self.output_dir, "splits")
    @property
    def stage1_ckpt(self):         return os.path.join(self.model_dir, f"{self.model}_stage1_best.pth")
    @property
    def stage2_ckpt(self):         return os.path.join(self.model_dir, f"{self.model}_fsl_best.pth")

    def make_dirs(self):
        for d in (self.model_dir, self.report_dir, self.analysis_dir, self.splits_dir):
            os.makedirs(d, exist_ok=True)

    def summary(self):
        return "\n".join(f"  {k:24s}: {v}" for k, v in asdict(self).items())


# Values in final.py that differ from SwinMamba-Proto.
BASELINE_OVERRIDES = dict(
    model="baseline",
    backbone_name="swin_tiny_patch4_window7_224",
    swin_checkpoint=None,          # final.py let timm load pretrained weights
    num_workers=8,
    k_shot=10,
    episodes_per_epoch=300,
    supcon_temperature=0.15,
    lambda_supcon=0.2,
    lambda_proto_sep=0.0,          # no prototype-separation loss in the baseline
    stage1_enabled=False,          # baseline is trained episodically only
    patience=5,
    lr=1e-4,
    proto_seed_per_epoch=False,    # baseline always sampled prototypes with seed 42
    tsne_show_prototypes=True,
)


def get_config(model: str = "swinmamba", **overrides) -> Config:
    cfg = Config()
    if model == "baseline":
        cfg = replace(cfg, **BASELINE_OVERRIDES)
    elif model != "swinmamba":
        raise ValueError(f"Unknown model '{model}' (use 'swinmamba' or 'baseline')")
    overrides = {k: v for k, v in overrides.items() if v is not None}
    return replace(cfg, **overrides)

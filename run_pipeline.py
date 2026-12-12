#!/usr/bin/env python
"""
SwinMamba-Proto: the whole experiment in one flow.

    prep  ->  splits  ->  stage1  ->  stage2  ->  evaluate

Examples
--------
Full reproduction (SwinMamba-Proto):
    python run_pipeline.py

Baseline:
    python run_pipeline.py --model baseline

Export the split lists and the image-overlap report only:
    python run_pipeline.py --steps splits

Re-use existing Stage 1 weights and only train Stage 2 + evaluate:
    python run_pipeline.py --steps stage2,evaluate --stage1-ckpt path/to/stage1.pth

Evaluate an existing trained checkpoint only:
    python run_pipeline.py --steps evaluate --checkpoint path/to/swinmamba_fsl_best.pth
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fsl.config import get_config
from fsl.env import setup_environment

ALL_STEPS = ["prep", "splits", "stage1", "stage2", "evaluate"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["swinmamba", "baseline"], default="swinmamba")
    ap.add_argument("--steps", default="all",
                    help=f"comma list from {ALL_STEPS} or 'all' (default). Steps always run in pipeline order.")
    ap.add_argument("--xbd-root", help="folder with master/, split_buildings_256/ and the index CSVs "
                                       "(default: $XBD_ROOT or ../xbd next to this repository)")
    ap.add_argument("--output-dir", help="where models/, reports/, analysis/, splits/ go (default: ./outputs)")
    ap.add_argument("--swin-checkpoint", help="local Swin ImageNet weights (default: $SWIN_CHECKPOINT; otherwise timm downloads them)")
    ap.add_argument("--stage1-ckpt", help="use these Stage 1 weights instead of training Stage 1")
    ap.add_argument("--checkpoint", help="evaluate this trained (Stage 2) checkpoint")
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--max-epochs", type=int, help="override Stage 2 max epochs (e.g. for a quick test)")
    ap.add_argument("--stage1-epochs", type=int, help="override Stage 1 epochs")
    ap.add_argument("--episodes-per-epoch", type=int)
    ap.add_argument("--force", action="store_true",
                    help="redo steps whose outputs already exist (data prep, Stage 1)")
    return ap.parse_args()


def main():
    args = parse_args()
    steps = ALL_STEPS if args.steps == "all" else [s.strip() for s in args.steps.split(",")]
    bad = set(steps) - set(ALL_STEPS)
    if bad:
        sys.exit(f"Unknown step(s): {bad}. Choose from {ALL_STEPS}.")

    cfg = get_config(args.model, xbd_root=args.xbd_root, output_dir=args.output_dir,
                     swin_checkpoint=args.swin_checkpoint, num_workers=args.num_workers,
                     max_epochs=args.max_epochs, stage1_epochs=args.stage1_epochs,
                     episodes_per_epoch=args.episodes_per_epoch)
    cfg.make_dirs()
    print("=" * 72)
    print(f"  SwinMamba-Proto pipeline | model={cfg.model} | steps={steps}")
    print("=" * 72)
    print(cfg.summary())

    # ── 1. Data prep (no torch needed) ───────────────────────────────────────
    if "prep" in steps:
        from fsl import data_prep
        data_prep.run(cfg, force=args.force)

    # ── 1b. Split lists + overlap report (no torch needed) ───────────────────
    if "splits" in steps:
        from fsl import splits
        splits.run(cfg)
    if not any(s in steps for s in ("stage1", "stage2", "evaluate")):
        return

    setup_environment()                     # CUDA vars + mamba_ssm path, before torch/mamba import
    import torch
    from fsl.env import get_device, seed_everything
    from fsl.datasets import make_eval_loaders
    from fsl.models import build_model, load_weights
    from fsl import stage1, stage2, evaluate

    seed_everything(cfg.seed)
    device = get_device()
    print(f"Device: {device}")

    # A fresh ImageNet-pretrained backbone is only needed if we train from scratch.
    training_from_scratch = ("stage1" in steps and cfg.stage1_enabled and not args.stage1_ckpt) or \
                            ("stage2" in steps and not cfg.stage1_enabled)
    model = build_model(cfg, pretrained_backbone=training_from_scratch).to(device)
    val_loader, test_loader = make_eval_loaders(cfg)

    # ── 2. Stage 1 ───────────────────────────────────────────────────────────
    if "stage1" in steps or "stage2" in steps:
        if not cfg.stage1_enabled:
            print("[stage1] not used for this model")
        elif args.stage1_ckpt:
            print(f"[stage1] loading given weights: {args.stage1_ckpt}")
            load_weights(model, args.stage1_ckpt, device)
            if os.path.abspath(args.stage1_ckpt) != os.path.abspath(cfg.stage1_ckpt):
                shutil.copy(args.stage1_ckpt, cfg.stage1_ckpt)
        elif "stage1" in steps and (args.force or not os.path.exists(cfg.stage1_ckpt)):
            stage1.run(cfg, model, val_loader, device)
        elif os.path.exists(cfg.stage1_ckpt):
            print(f"[stage1] found {cfg.stage1_ckpt} — loading it (use --force to retrain)")
            load_weights(model, cfg.stage1_ckpt, device)
        else:
            sys.exit("[stage1] no Stage 1 weights. Run the stage1 step or pass --stage1-ckpt.")

    # ── 3. Stage 2 ───────────────────────────────────────────────────────────
    if "stage2" in steps:
        stage2.run(cfg, model, val_loader, device)

    # ── 4. Evaluate ──────────────────────────────────────────────────────────
    if "evaluate" in steps:
        ckpt = args.checkpoint or cfg.stage2_ckpt
        if not os.path.exists(ckpt):
            sys.exit(f"[evaluate] checkpoint not found: {ckpt}")
        info = load_weights(model, ckpt, device)
        print(f"[evaluate] {ckpt} | epoch {info.get('epoch', 'n/a')} | val F1 {info.get('val_f1', 'n/a')}")
        evaluate.run(cfg, model, val_loader, test_loader, device)

    print("\n✅ Pipeline finished. Outputs in", cfg.output_dir)


if __name__ == "__main__":
    main()

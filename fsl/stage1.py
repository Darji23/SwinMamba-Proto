"""
Step 2 — Stage 1: supervised pretraining of backbone + SS2D Mamba (SwinMamba-Proto only).

Source: the Stage 1 block of FSL_swinmamba.py, which ran to completion in job 25891
(best val macro F1 0.7209 -> p3_stage1_best.pth).

Model embedding -> SupervisedHead -> per-class focal loss, AdamW, OneCycleLR,
gradient accumulation x4, early stopping on prototype-based val macro F1.
"""
import math
import os
from datetime import datetime

import numpy as np
import torch
from torch.optim.lr_scheduler import OneCycleLR
from tqdm.auto import tqdm

from .datasets import make_stage1_loader
from .engine import build_prototypes, validate_proto
from .losses import FocalLossPerClass
from .models import SupervisedHead


def run(cfg, model, val_loader, device):
    train_ds, loader = make_stage1_loader(cfg)
    head = SupervisedHead(cfg.embed_dim, 4).to(device)
    focal = FocalLossPerClass(weight=torch.tensor(cfg.stage1_class_weights, device=device),
                              gamma_per_class=cfg.stage1_focal_gammas)
    params = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.stage1_lr, weight_decay=cfg.stage1_weight_decay)

    # NOTE (kept for fidelity): the original sized the schedule with the non-drop_last train
    # loader (ceil(N/64) steps/epoch) but only steps it once per optimizer step (every
    # grad_accum batches). The LR therefore covers ~1/4 of the one-cycle schedule: 10%
    # warm-up then a gentle decay, never reaching the final annealed LR.
    steps_per_epoch = math.ceil(len(train_ds) / cfg.batch_size)
    scheduler = OneCycleLR(optimizer, max_lr=cfg.stage1_lr, epochs=cfg.stage1_epochs,
                           steps_per_epoch=steps_per_epoch, pct_start=cfg.stage1_warmup_pct,
                           anneal_strategy='cos')

    print("=" * 72)
    print("  STAGE 1 — SUPERVISED PRETRAINING")
    print("=" * 72)
    print(f"  Epochs {cfg.stage1_epochs} | patience {cfg.stage1_patience} | LR {cfg.stage1_lr} (OneCycle)")
    print(f"  Batch {cfg.stage1_batch_size} x accum {cfg.stage1_grad_accum} | wd {cfg.stage1_weight_decay}")
    print(f"  Loss: per-class focal, gammas={cfg.stage1_focal_gammas}, weights={cfg.stage1_class_weights}")
    print(f"  Checkpoint: {cfg.stage1_ckpt}")
    print("=" * 72)

    best_f1, patience, t0 = 0.0, 0, datetime.now()
    accum = cfg.stage1_grad_accum

    def optimizer_step():
        torch.nn.utils.clip_grad_norm_(params, max_norm=cfg.grad_clip)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    for epoch in range(1, cfg.stage1_epochs + 1):
        model.train(); head.train()
        losses = []
        optimizer.zero_grad()
        step = -1
        for step, batch in enumerate(tqdm(loader, desc=f"S1 ep{epoch:02d}", unit="batch", leave=False)):
            emb = model.forward_embed(batch["pre"].to(device), batch["post"].to(device))
            loss = focal(head(emb), batch["label"].to(device)) / accum
            loss.backward()
            if (step + 1) % accum == 0:
                optimizer_step()
            losses.append(loss.item() * accum)
        if (step + 1) % accum != 0:
            optimizer_step()

        protos = build_prototypes(model, cfg, device, seed=42 + epoch)
        f1, wf1, pc, _ = validate_proto(model, val_loader, device, protos)
        print(f"  S1 ep{epoch:02d}/{cfg.stage1_epochs} | loss={np.mean(losses):.4f} "
              f"| Macro={f1:.4f} Weighted={wf1:.4f} | no-dmg={pc[0]:.3f} minor={pc[1]:.3f} "
              f"major={pc[2]:.3f} dest={pc[3]:.3f} | {(datetime.now() - t0).total_seconds() / 60:.1f}min")

        if f1 > best_f1:
            best_f1, patience = f1, 0
            torch.save(model.state_dict(), cfg.stage1_ckpt)
            print(f"  ✅ Stage 1 checkpoint saved (Macro={best_f1:.4f})")
        else:
            patience += 1
            if patience >= cfg.stage1_patience:
                print(f"  ⛔ Stage 1 early stop at epoch {epoch} (best F1={best_f1:.4f})")
                break

    model.load_state_dict(torch.load(cfg.stage1_ckpt, map_location=device, weights_only=True))
    print(f"  Stage 1 done in {(datetime.now() - t0).total_seconds() / 60:.1f} min | best F1 {best_f1:.4f}")
    del head, optimizer, scheduler, loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_f1

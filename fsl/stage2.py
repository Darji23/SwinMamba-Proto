"""
Step 3 — Stage 2: episodic few-shot training (prototypical + SupCon [+ prototype separation]).

Source: StageTwo.py (job 26246, the run behind the reported SwinMamba-Proto results) and,
for the baseline, the training loop of final.py.
"""
from datetime import datetime

import numpy as np
import torch
from tqdm.auto import tqdm

from .config import CLASS_NAMES
from .datasets import make_episodic_loader
from .engine import build_prototypes, train_one_episode, validate_proto
from .losses import SupConLoss


def run(cfg, model, val_loader, device):
    episodic_loader = make_episodic_loader(cfg)
    supcon = SupConLoss(temperature=cfg.supcon_temperature).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_epochs, eta_min=cfg.eta_min)

    loss_str = f"L_proto + {cfg.lambda_supcon}·L_SupCon"
    if cfg.lambda_proto_sep > 0:
        loss_str += f" + {cfg.lambda_proto_sep}·L_proto_sep (margin {cfg.proto_sep_margin})"
    print("=" * 72)
    print(f"  STAGE 2 — {cfg.model} episodic FSL training")
    print("=" * 72)
    print(f"  {cfg.n_way}-way {cfg.k_shot}-shot, {cfg.n_query} query | {cfg.episodes_per_epoch} episodes/epoch")
    print(f"  Max epochs {cfg.max_epochs} | patience {cfg.patience} | LR {cfg.lr} cosine -> {cfg.eta_min}")
    print(f"  Loss: {loss_str} | SupCon temp {cfg.supcon_temperature}")
    print(f"  Checkpoint: {cfg.stage2_ckpt}")
    print("=" * 72)

    best_f1, patience, t0 = -1.0, 0, datetime.now()
    print_every = max(1, cfg.episodes_per_epoch // 5)

    for epoch in range(1, cfg.max_epochs + 1):
        te = datetime.now()
        lp, ls, lt, accs = [], [], [], []
        print(f"┌─ Epoch {epoch:02d}/{cfg.max_epochs}")
        bar = tqdm(enumerate(episodic_loader, start=1), total=cfg.episodes_per_epoch,
                   desc=f"  Episodes (ep {epoch:02d})", unit="ep", leave=False)
        for i, batch in bar:
            a, b, c, d = train_one_episode(model, batch, optimizer, supcon, cfg, device)
            lp.append(a); ls.append(b); lt.append(c); accs.append(d)
            if i % print_every == 0 or i == cfg.episodes_per_epoch:
                print(f"│  Episode {i:3d}/{cfg.episodes_per_epoch} | L_total={np.mean(lt):.4f} "
                      f"(proto={np.mean(lp):.4f} supcon={np.mean(ls):.4f}) | acc={np.mean(accs):.4f}")

        scheduler.step()
        seed = 42 + epoch if cfg.proto_seed_per_epoch else 42
        protos = build_prototypes(model, cfg, device, seed=seed)
        f1, wf1, pc, cm = validate_proto(model, val_loader, device, protos)

        is_best = f1 > best_f1
        print(f"│  LR {scheduler.get_last_lr()[0]:.2e} | train L_total={np.mean(lt):.4f} acc={np.mean(accs):.4f}")
        print(f"│  Val Macro F1 {f1:.4f}{'  ★ NEW BEST' if is_best else ''} | Weighted F1 {wf1:.4f}")
        print(f"│  Per-class: no-dmg={pc[0]:.3f} minor={pc[1]:.3f} major={pc[2]:.3f} dest={pc[3]:.3f}")
        print(f"│  Epoch {(datetime.now() - te).total_seconds():.0f}s | total {(datetime.now() - t0).total_seconds() / 60:.1f} min")
        if epoch % 5 == 0:
            for r, row in enumerate(cm):
                print(f"│    [{CLASS_NAMES[r]:15s}] " + "  ".join(f"{v:5d}" for v in row))

        if is_best:
            best_f1, patience = f1, 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "prototypes": protos.cpu(),
                        "val_f1": f1, "val_weighted_f1": wf1, "per_class_f1": list(map(float, pc))},
                       cfg.stage2_ckpt)
            print(f"│  ✅ checkpoint saved -> {cfg.stage2_ckpt}")
        else:
            patience += 1
            print(f"│  No improvement — patience {patience}/{cfg.patience}")
            if patience >= cfg.patience:
                print(f"└─ ⛔ Early stopping at epoch {epoch}")
                break
        print("└" + "─" * 70)

    print(f"  Stage 2 done in {(datetime.now() - t0).total_seconds() / 60:.1f} min | best val macro F1 {best_f1:.4f}")
    return best_f1

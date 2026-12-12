"""
Step 4 — Evaluation on validation + test sets.

Source: Phase 06 of StageTwo.py / StageTwo_TestOnly.py / final.py.
Outputs in outputs/reports/:
  <model>_{val,test}_report.txt, <model>_{val,test}_cm.{png,npy},
  <model>_val_tsne.png, <model>_test_embs.npy
"""
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .config import CLASS_NAMES
from .engine import build_prototypes, plot_cm, predict_proto

TSNE_COLORS = ["#2196F3", "#FF9800", "#F44336", "#9C27B0"]


def _metrics(y_true, y_pred):
    return dict(macro=f1_score(y_true, y_pred, average="macro"),
                weighted=f1_score(y_true, y_pred, average="weighted"),
                per_class=f1_score(y_true, y_pred, average=None),
                cm=confusion_matrix(y_true, y_pred),
                report=classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))


def _write_report(path, title, m, extra=""):
    with open(path, "w") as f:
        f.write(f"{title} ({datetime.now():%Y-%m-%d %H:%M:%S})\n{'=' * 70}\n")
        f.write(f"Macro F1     : {m['macro']:.4f}\n")
        f.write(f"Weighted F1  : {m['weighted']:.4f}\n")
        f.write(f"Per-class F1 : {m['per_class']}\n\n")
        f.write(m["report"] + "\n")
        f.write(f"Confusion Matrix:\n{m['cm']}\n")
        f.write(extra)
    print(f"  saved {path}")


def _tsne(embs, labels, prototypes, show_protos, title, path):
    from sklearn.manifold import TSNE
    data = np.vstack([embs, prototypes]) if show_protos else embs
    kw = dict(n_components=2, perplexity=min(30, len(embs) // 4), random_state=42)
    try:
        tsne = TSNE(max_iter=1000, **kw)          # scikit-learn >= 1.5
    except TypeError:
        tsne = TSNE(n_iter=1000, **kw)
    red = tsne.fit_transform(data)
    pts, prot = (red[:-4], red[-4:]) if show_protos else (red, None)
    fig, ax = plt.subplots(figsize=(8, 7))
    for c, (name, col) in enumerate(zip(CLASS_NAMES, TSNE_COLORS)):
        m = labels == c
        ax.scatter(pts[m, 0], pts[m, 1], c=col, label=name, alpha=0.7, s=40, edgecolors="none")
        if show_protos:
            ax.scatter(prot[c, 0], prot[c, 1], c=col, marker="*", s=300, edgecolors="black",
                       linewidths=0.8, label=f"{name} (proto)", zorder=5)
    ax.set_title(title); ax.legend(loc="upper right", fontsize=8); ax.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close(fig)
    print(f"  saved {path}")


def run(cfg, model, val_loader, test_loader, device):
    name = {"swinmamba": "SwinMamba-Proto", "baseline": "Siamese Swin-Tiny baseline"}[cfg.model]
    rd = cfg.report_dir
    print("=" * 72)
    print(f"  EVALUATION — {name}")
    print("=" * 72)

    protos = build_prototypes(model, cfg, device, seed=42)

    # ── Validation ───────────────────────────────────────────────────────────
    y, p, embs = predict_proto(model, val_loader, device, protos, keep_embeddings=True)
    mv = _metrics(y, p)
    print(f"\n=== {name} — VALIDATION ===\nMacro F1 {mv['macro']:.4f} | Weighted F1 {mv['weighted']:.4f}\n{mv['report']}")
    plot_cm(mv["cm"], f"{name} — Validation", os.path.join(rd, f"{cfg.model}_val_cm.png"), "Blues")
    np.save(os.path.join(rd, f"{cfg.model}_val_cm.npy"), mv["cm"])
    try:
        _tsne(embs.numpy(), y, protos.cpu().numpy(), cfg.tsne_show_prototypes,
              f"{name} — t-SNE Validation Embeddings", os.path.join(rd, f"{cfg.model}_val_tsne.png"))
    except Exception as e:
        print(f"  t-SNE skipped: {e}")
    _write_report(os.path.join(rd, f"{cfg.model}_val_report.txt"), f"{name} Validation Report", mv)

    # ── Test ─────────────────────────────────────────────────────────────────
    y, p, embs = predict_proto(model, test_loader, device, protos, keep_embeddings=True)
    mt = _metrics(y, p)
    print(f"\n=== {name} — TEST ===\nMacro F1 {mt['macro']:.4f} | Weighted F1 {mt['weighted']:.4f}\n{mt['report']}")
    plot_cm(mt["cm"], f"{name} — Test", os.path.join(rd, f"{cfg.model}_test_cm.png"), "Reds")

    lines = ["\nEmbedding space quality:"]
    labels_t, protos_c = torch.tensor(y), protos.cpu()
    for c in range(4):
        ce = embs[labels_t == c]
        if len(ce) < 2:
            continue
        lines.append(f"  {CLASS_NAMES[c]:15s}: intra-class dist={torch.cdist(ce, ce).mean().item():.3f} | "
                     f"mean dist to prototype={torch.cdist(ce, protos_c[c:c + 1]).mean().item():.3f}")
    lines.append("\nInter-class prototype distances (lower = harder to separate):")
    for i in range(4):
        for j in range(i + 1, 4):
            lines.append(f"  {CLASS_NAMES[i]} vs {CLASS_NAMES[j]}: "
                         f"{torch.cdist(protos_c[i:i + 1], protos_c[j:j + 1]).item():.3f}")
    extra = "\n".join(lines) + "\n"
    print(extra)

    _write_report(os.path.join(rd, f"{cfg.model}_test_report.txt"), f"{name} Test Report", mt, extra)
    np.save(os.path.join(rd, f"{cfg.model}_test_cm.npy"), mt["cm"])
    np.save(os.path.join(rd, f"{cfg.model}_test_embs.npy"), embs.numpy())
    return mv, mt

"""Shared training / inference helpers used by every stage."""
import random

import matplotlib
matplotlib.use("Agg")                     # headless (SLURM) — save figures, never show
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from tqdm.auto import tqdm

from .config import CLASS_NAMES
from .datasets import load_index, load_pair
from .losses import prototypical_loss, prototype_separation_loss


def train_one_episode(model, batch, optimizer, supcon_loss, cfg, device):
    """One episodic step. Loss = L_proto + λ_supcon·L_SupCon + λ_sep·L_proto_sep."""
    model.train()
    optimizer.zero_grad()
    g = lambda k: batch[k].squeeze(0).to(device)
    s_lab, q_lab = g("support_labels"), g("query_labels")

    s_emb = model.forward_embed(g("support_pre"), g("support_post"))
    q_emb = model.forward_embed(g("query_pre"), g("query_post"))

    l_proto, acc, protos = prototypical_loss(s_emb, s_lab, q_emb, q_lab)
    l_supcon = supcon_loss(torch.cat([s_emb, q_emb]), torch.cat([s_lab, q_lab]))
    loss = l_proto + cfg.lambda_supcon * l_supcon
    if cfg.lambda_proto_sep > 0:
        loss = loss + cfg.lambda_proto_sep * prototype_separation_loss(protos, cfg.proto_sep_margin)

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
    optimizer.step()
    return l_proto.item(), l_supcon.item(), loss.item(), acc


@torch.no_grad()
def build_prototypes(model, cfg, device, seed=42):
    """Class prototypes = mean embedding of a balanced sample of the training set
    (up to proto_max_per_class per class, sampled with random_state=seed).
    SwinMamba-Proto also re-seeded the global RNGs here (which steers the next epoch's
    episode sampling); the baseline did not — controlled by cfg.proto_seed_per_epoch."""
    if cfg.proto_seed_per_epoch:
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    df = load_index(cfg.train_csv, cfg.xbd_root)
    parts = []
    for c in range(4):
        cdf = df[df["label"] == c]
        parts.append(cdf.sample(min(cfg.proto_max_per_class, len(cdf)), random_state=seed))
    df_bal = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)

    model.eval()
    embs, labels = [], []
    bs = cfg.proto_batch_size
    for start in tqdm(range(0, len(df_bal), bs), desc="Building prototypes", unit="batch", leave=False):
        chunk = df_bal.iloc[start:start + bs]
        pairs = [load_pair(row) for _, row in chunk.iterrows()]
        pre = torch.stack([p[0] for p in pairs]).to(device)
        post = torch.stack([p[1] for p in pairs]).to(device)
        embs.append(model.forward_embed(pre, post).cpu())
        labels.extend(chunk["label"].tolist())
    embs, labels = torch.cat(embs), torch.tensor(labels)
    return torch.stack([embs[labels == c].mean(0) for c in range(4)]).to(device)


@torch.no_grad()
def predict_proto(model, loader, device, prototypes, keep_embeddings=False):
    """Nearest-prototype prediction over a loader. Returns y_true, y_pred, embeddings|None."""
    model.eval()
    y_true, y_pred, embs = [], [], []
    for batch in tqdm(loader, desc="Inference", unit="batch", leave=False):
        emb = model.forward_embed(batch["pre"].to(device), batch["post"].to(device))
        preds = (-torch.cdist(emb, prototypes, p=2).pow(2)).argmax(dim=1)
        y_true.extend(batch["label"].tolist())
        y_pred.extend(preds.cpu().tolist())
        if keep_embeddings:
            embs.append(emb.cpu())
    return np.array(y_true), np.array(y_pred), (torch.cat(embs) if keep_embeddings else None)


def validate_proto(model, loader, device, prototypes):
    y_true, y_pred, _ = predict_proto(model, loader, device, prototypes)
    return (f1_score(y_true, y_pred, average="macro"),
            f1_score(y_true, y_pred, average="weighted"),
            f1_score(y_true, y_pred, average=None),
            confusion_matrix(y_true, y_pred))


def plot_cm(cm, title, save_path, cmap="Blues"):
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm, cmap=cmap)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right"); ax.set_yticklabels(CLASS_NAMES)
    ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im, ax=ax); plt.tight_layout()
    plt.savefig(save_path, dpi=200); plt.close(fig)
    print(f"  saved {save_path}")

"""
Datasets and loaders: synchronised pre/post augmentation, standard pair dataset,
and the episodic (N-way K-shot) dataset used in Stage 2.
"""
import os
import random

import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import CLASS_NAMES

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_to_tensor_norm = transforms.Compose([transforms.ToTensor(),
                                      transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])


def resolve_path(p, xbd_root):
    """Index CSVs store image paths either as '../xbd/...' (original runs, relative to the
    code folder), relative to xbd_root (new prep step), or absolute."""
    if os.path.isabs(p):
        return p
    norm = p.replace("\\", "/")
    for prefix in ("../xbd/", "./xbd/", "xbd/"):
        if norm.startswith(prefix):
            norm = norm[len(prefix):]
            break
    return os.path.join(xbd_root, norm)


def load_index(csv_path, xbd_root):
    df = pd.read_csv(csv_path)
    df["pre_path"] = df["pre_path"].map(lambda p: resolve_path(p, xbd_root))
    df["post_path"] = df["post_path"].map(lambda p: resolve_path(p, xbd_root))
    return df


class PairTransform:
    """Same random flip / rotation / brightness / contrast applied to both pre and post."""
    def __init__(self, hflip_prob=0.5, vflip_prob=0.1, rotation_deg=15, brightness=0.1, contrast=0.1):
        self.hflip_prob, self.vflip_prob = hflip_prob, vflip_prob
        self.rotation_deg, self.brightness, self.contrast = rotation_deg, brightness, contrast

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg.hflip_prob, cfg.vflip_prob, cfg.rotation_deg, cfg.brightness, cfg.contrast)

    def __call__(self, img_pre, img_post):
        do_hflip = random.random() < self.hflip_prob
        do_vflip = random.random() < self.vflip_prob
        angle = random.uniform(-self.rotation_deg, self.rotation_deg) if self.rotation_deg else 0.0
        bri = 1.0 + random.uniform(-self.brightness, self.brightness) if self.brightness else 1.0
        con = 1.0 + random.uniform(-self.contrast, self.contrast) if self.contrast else 1.0

        def apply_all(im):
            if do_hflip: im = ImageOps.mirror(im)
            if do_vflip: im = ImageOps.flip(im)
            if angle != 0.0: im = im.rotate(angle, resample=Image.BILINEAR, expand=False)
            if self.brightness: im = ImageEnhance.Brightness(im).enhance(bri)
            if self.contrast: im = ImageEnhance.Contrast(im).enhance(con)
            return im

        return _to_tensor_norm(apply_all(img_pre)), _to_tensor_norm(apply_all(img_post))


def load_pair(row, pair_transform=None):
    img_pre = Image.open(row["pre_path"]).convert("RGB")
    img_post = Image.open(row["post_path"]).convert("RGB")
    if pair_transform is not None:
        return pair_transform(img_pre, img_post)
    return _to_tensor_norm(img_pre), _to_tensor_norm(img_post)


class SiameseBuildDataset(Dataset):
    def __init__(self, index_csv, xbd_root, pair_transform=None):
        self.df = load_index(index_csv, xbd_root)
        self.pair_transform = pair_transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pre, post = load_pair(row, self.pair_transform)
        return {"pre": pre, "post": post,
                "label": torch.tensor(int(row["label"]), dtype=torch.long),
                "building_id": row["building_id"]}


class EpisodicDataset(Dataset):
    """
    Each item is one episode: n_way classes x (k_shot support + n_query query) pairs.
    Minority-class indices are repeated so every class pool is ~the size of the largest.
    Sampling uses Python's global `random`, as in the original runs.
    """
    def __init__(self, index_csv, xbd_root, pair_transform=None,
                 n_way=4, k_shot=15, n_query=10, episodes=200):
        self.df = load_index(index_csv, xbd_root)
        self.pair_transform = pair_transform
        self.n_way, self.k_shot, self.n_query, self.episodes = n_way, k_shot, n_query, episodes

        counts = self.df["label"].value_counts().sort_index().to_dict()
        max_cnt = max(counts.values())
        self.class_indices = {}
        for c in range(4):
            idxs = self.df[self.df["label"] == c].index.tolist()
            repeat = max(1, round(max_cnt / max(len(idxs), 1)))
            self.class_indices[c] = idxs * repeat

        print(f"EpisodicDataset | n_way={n_way} k_shot={k_shot} n_query={n_query} episodes={episodes}")
        for c in range(4):
            print(f"  Class {c} ({CLASS_NAMES[c]:15s}): "
                  f"{counts.get(c, 0):6d} original -> {len(self.class_indices[c]):6d} pool")

    def __len__(self):
        return self.episodes

    def __getitem__(self, _):
        s_pre, s_post, s_lab, q_pre, q_post, q_lab = [], [], [], [], [], []
        need = self.k_shot + self.n_query
        for c in range(self.n_way):
            pool = self.class_indices[c]
            selected = random.sample(pool, min(need, len(pool)))
            if len(pool) < need:
                selected = random.choices(pool, k=need)
            for i, idx in enumerate(selected[:need]):
                pre, post = load_pair(self.df.loc[idx], self.pair_transform)
                if i < self.k_shot:
                    s_pre.append(pre); s_post.append(post); s_lab.append(c)
                else:
                    q_pre.append(pre); q_post.append(post); q_lab.append(c)
        return {"support_pre": torch.stack(s_pre), "support_post": torch.stack(s_post),
                "support_labels": torch.tensor(s_lab, dtype=torch.long),
                "query_pre": torch.stack(q_pre), "query_post": torch.stack(q_post),
                "query_labels": torch.tensor(q_lab, dtype=torch.long)}


# ─────────────────────────────────────────────────────────────────────────────
def _loader(ds, cfg, batch_size, shuffle=False, drop_last=False):
    kw = dict(batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
              num_workers=cfg.num_workers, pin_memory=True)
    if cfg.num_workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=cfg.prefetch_factor)
    return DataLoader(ds, **kw)


def make_eval_loaders(cfg):
    """Validation + test loaders (no augmentation)."""
    val_ds = SiameseBuildDataset(cfg.val_csv, cfg.xbd_root)
    test_ds = SiameseBuildDataset(cfg.test_csv, cfg.xbd_root)
    print(f"Eval loaders | val={len(val_ds)}  test={len(test_ds)}")
    return _loader(val_ds, cfg, cfg.batch_size), _loader(test_ds, cfg, cfg.batch_size)


def make_stage1_loader(cfg):
    """Full augmented training set, shuffled, used for Stage 1 supervised pretraining."""
    train_ds = SiameseBuildDataset(cfg.train_csv, cfg.xbd_root, PairTransform.from_config(cfg))
    return train_ds, _loader(train_ds, cfg, cfg.stage1_batch_size, shuffle=True, drop_last=True)


def make_episodic_loader(cfg):
    ds = EpisodicDataset(cfg.train_csv, cfg.xbd_root, PairTransform.from_config(cfg),
                         n_way=cfg.n_way, k_shot=cfg.k_shot, n_query=cfg.n_query,
                         episodes=cfg.episodes_per_epoch)
    # num_workers=0: episodes rely on the main process' random state
    return DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)

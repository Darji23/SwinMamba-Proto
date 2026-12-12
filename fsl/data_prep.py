"""
Step 1 — Data preparation: raw xBD  ->  paired 256x256 building crops  ->  split CSVs.

Merges data_analysis.py, extract_buildings.py (+ extract_256.py) and
indexing_and_splitting.py. Every sub-step is skipped when its output already
exists, so running this against the existing ../xbd folder changes nothing and
keeps the original train/val/test split.

Sub-steps:
  1a  verify pre/post pairs + class distribution report   -> analysis/class_distribution_report.txt
  1b  crop each building (bbox + 15 px padding)           -> xbd/split_buildings/<class>/
  1c  image dimension report                              -> analysis/image_dimensions_report.txt
  1d  pad to square + resize to 256                       -> xbd/split_buildings_256/<class>/
  1e  pair index + stratified 70/15/15 split (seed 42)    -> xbd/{dataset,train,val,test}_index.csv
"""
import glob
import json
import os
import re
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd

from .config import CLASS_MAP

IMG_EXTS = {".png", ".jpg", ".jpeg"}


# ─────────────────────────────────────────────────────────────────────────────
# Minimal polygon helpers (shapely replacement used in the original runs)
# ─────────────────────────────────────────────────────────────────────────────
class Polygon:
    def __init__(self, coords):
        self.coords = np.array(coords, dtype=np.float64)

    @property
    def bounds(self):
        return (self.coords[:, 0].min(), self.coords[:, 1].min(),
                self.coords[:, 0].max(), self.coords[:, 1].max())

    @property
    def area(self):
        x, y = self.coords[:, 0], self.coords[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

    def intersects(self, other):
        b1, b2 = self.bounds, other.bounds
        if b1[2] < b2[0] or b2[2] < b1[0] or b1[3] < b2[1] or b2[3] < b1[1]:
            return False
        return self.intersection(other).area > 0

    def intersection(self, other):
        import cv2
        ret, pts = cv2.intersectConvexConvex(self.coords.astype(np.float32),
                                             other.coords.astype(np.float32))
        if ret == 0 or pts is None or len(pts) == 0:
            return _EmptyPolygon()
        return Polygon(pts.reshape(-1, 2))


class _EmptyPolygon:
    area = 0.0


def wkt_loads(wkt_str):
    wkt_str = wkt_str.strip()
    if wkt_str.upper().startswith("MULTIPOLYGON"):
        match = re.search(r'\(\(\(([^)]+)\)\)', wkt_str)
    else:
        match = re.search(r'\(([^()]+)\)', wkt_str)
    if not match:
        raise ValueError(f"Cannot parse WKT: {wkt_str}")
    coords = []
    for pair in match.group(1).strip().split(','):
        parts = pair.strip().split()
        if len(parts) >= 2:
            coords.append((float(parts[0]), float(parts[1])))
    return Polygon(coords)


def get_iou(p1, p2):
    if not p1.intersects(p2):
        return 0.0
    inter = p1.intersection(p2).area
    union = p1.area + p2.area - inter
    return inter / union if union > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# 1a — pair check + class distribution
# ─────────────────────────────────────────────────────────────────────────────
def class_distribution_report(cfg):
    out_file = os.path.join(cfg.analysis_dir, "class_distribution_report.txt")
    labels_dir = os.path.join(cfg.master_dir, "labels")
    images_dir = os.path.join(cfg.master_dir, "images")

    files = os.listdir(images_dir)
    pre = {f.replace('_pre_disaster.png', '') for f in files if f.endswith('_pre_disaster.png')}
    post = {f.replace('_post_disaster.png', '') for f in files if f.endswith('_post_disaster.png')}
    print(f"  pre: {len(pre)}  post: {len(post)}  matched pairs: {len(pre & post)}")
    if pre - post: print("  Missing post for:", sorted(pre - post))
    if post - pre: print("  Missing pre for:", sorted(post - pre))

    counts, total = Counter(), 0
    for fp in glob.glob(os.path.join(labels_dir, "*_post_disaster.json")):
        with open(fp) as f:
            data = json.load(f)
        for feat in data.get("features", {}).get("xy", []):
            counts[feat["properties"].get("subtype", "un-classified")] += 1
            total += 1

    df = pd.DataFrame([{"Damage Class": k, "Count": v, "Percentage": f"{100 * v / total:.2f}%"}
                       for k, v in counts.items()]).sort_values("Count", ascending=False)
    text = "\n".join(["=" * 50, "         xBD CLASS DISTRIBUTION REPORT", "=" * 50,
                      df.to_string(index=False), "=" * 50,
                      f"Total Buildings Analyzed: {total}", f"Generated On: {datetime.now()}", "=" * 50])
    print(text)
    with open(out_file, "w") as f:
        f.write(text)
    print(f"  -> {out_file}")


# ─────────────────────────────────────────────────────────────────────────────
# 1b — building crops
# ─────────────────────────────────────────────────────────────────────────────
def extract_buildings(cfg):
    import cv2
    pad = cfg.crop_padding
    for cat in list(CLASS_MAP) + ["un-classified"]:
        os.makedirs(os.path.join(cfg.crops_dir, cat), exist_ok=True)

    img_dir = os.path.join(cfg.master_dir, "images")
    lbl_dir = os.path.join(cfg.master_dir, "labels")
    post_jsons = glob.glob(os.path.join(lbl_dir, "*_post_disaster.json"))
    count = 0
    print(f"  Extracting buildings from {len(post_jsons)} scenes (padding={pad}px)...")

    def get_crop(img, poly):
        minx, miny, maxx, maxy = poly.bounds
        H, W, _ = img.shape
        y1, y2 = max(0, int(miny) - pad), min(H, int(maxy) + pad)
        x1, x2 = max(0, int(minx) - pad), min(W, int(maxx) + pad)
        return img[y1:y2, x1:x2]

    for i, post_json in enumerate(post_jsons, 1):
        base = os.path.basename(post_json).replace("_post_disaster.json", "")
        print(f"  [{i}/{len(post_jsons)}] {base} | buildings so far: {count}", end="\r")
        pre_json = post_json.replace("_post_disaster.json", "_pre_disaster.json")
        pre_img_p = os.path.join(img_dir, f"{base}_pre_disaster.png")
        post_img_p = os.path.join(img_dir, f"{base}_post_disaster.png")
        if not all(os.path.exists(p) for p in (pre_json, pre_img_p, post_img_p)):
            continue
        img_pre, img_post = cv2.imread(pre_img_p), cv2.imread(post_img_p)
        with open(pre_json) as f:
            pre_data = json.load(f)
        with open(post_json) as f:
            post_data = json.load(f)
        pre_polys = [wkt_loads(ft['wkt']) for ft in pre_data['features']['xy']]

        for post_feat in post_data['features']['xy']:
            damage = post_feat['properties'].get('subtype', 'un-classified')
            post_poly = wkt_loads(post_feat['wkt'])
            # Match the pre-disaster footprint with the highest IoU
            target_pre, best = post_poly, 0
            for p in pre_polys:
                iou = get_iou(post_poly, p)
                if iou > best:
                    best, target_pre = iou, p
            crop_pre, crop_post = get_crop(img_pre, target_pre), get_crop(img_post, post_poly)
            if crop_pre.size > 0 and crop_post.size > 0:
                fid = f"{base}_id{count}"
                cv2.imwrite(os.path.join(cfg.crops_dir, damage, f"{fid}_pre_disaster.png"), crop_pre)
                cv2.imwrite(os.path.join(cfg.crops_dir, damage, f"{fid}_post_disaster.png"), crop_post)
                count += 1
    print(f"\n  Saved {count} building pairs to {cfg.crops_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# 1c — dimension report
# ─────────────────────────────────────────────────────────────────────────────
def image_dimensions_report(cfg):
    from PIL import Image
    out_file = os.path.join(cfg.analysis_dir, "image_dimensions_report.txt")
    lines = ["Image Dimensions Report", "=" * 60, f"Base folder: {cfg.crops_dir}", ""]
    total, n_err = 0, 0
    cats = sorted(d for d in os.listdir(cfg.crops_dir) if os.path.isdir(os.path.join(cfg.crops_dir, d)))
    for cat in cats:
        lines += [f"Category: {cat}", "-" * 60]
        for fname in sorted(os.listdir(os.path.join(cfg.crops_dir, cat))):
            if os.path.splitext(fname)[1].lower() not in IMG_EXTS | {".tif", ".tiff", ".bmp"}:
                lines.append(f"  [SKIP non-image] {fname}")
                continue
            try:
                with Image.open(os.path.join(cfg.crops_dir, cat, fname)) as im:
                    w, h = im.size
            except Exception as e:
                lines.append(f"  [ERROR reading] {fname} -> {e}")
                n_err += 1
                continue
            total += 1
            lines.append(f"  {fname}  ->  ({w} x {h})")
        lines.append("")
    lines += ["=" * 60, f"Total images scanned: {total}", f"Total categories scanned: {len(cats)}",
              f"Unreadable images: {n_err}"]
    with open(out_file, "w") as f:
        f.write("\n".join(lines))
    print(f"  Scanned {total} crops ({n_err} unreadable) -> {out_file}")


# ─────────────────────────────────────────────────────────────────────────────
# 1d — pad to square + resize
# ─────────────────────────────────────────────────────────────────────────────
def resize_crops(cfg):
    from PIL import Image

    def pad_to_square(im):
        w, h = im.size
        side = max(w, h)
        new_im = Image.new("RGB", (side, side), (0, 0, 0))   # black padding, centred
        new_im.paste(im, ((side - w) // 2, (side - h) // 2))
        return new_im

    cats = sorted(d for d in os.listdir(cfg.crops_dir) if os.path.isdir(os.path.join(cfg.crops_dir, d)))
    for ci, cat in enumerate(cats, 1):
        src, dst = os.path.join(cfg.crops_dir, cat), os.path.join(cfg.crops_256_dir, cat)
        os.makedirs(dst, exist_ok=True)
        files = [f for f in sorted(os.listdir(src)) if os.path.splitext(f)[1].lower() in IMG_EXTS]
        print(f"  [{ci}/{len(cats)}] {cat}: {len(files)} images")
        for fname in files:
            with Image.open(os.path.join(src, fname)) as im:
                out = pad_to_square(im.convert("RGB")).resize((cfg.img_size, cfg.img_size),
                                                              resample=Image.BILINEAR)
                out.save(os.path.join(dst, fname))
    print(f"  Resized crops -> {cfg.crops_256_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# 1e — index + split
# ─────────────────────────────────────────────────────────────────────────────
def build_index_and_split(cfg):
    from sklearn.model_selection import train_test_split
    pat_pre = re.compile(r"(.+)_pre_disaster\.(png|jpg|jpeg)$", re.IGNORECASE)
    pat_post = re.compile(r"(.+)_post_disaster\.(png|jpg|jpeg)$", re.IGNORECASE)

    rows = []
    for cat in sorted(os.listdir(cfg.crops_256_dir)):
        cat_path = os.path.join(cfg.crops_256_dir, cat)
        if not os.path.isdir(cat_path) or cat not in CLASS_MAP:
            continue                                   # un-classified is dropped
        pairs = {}
        for fname in sorted(os.listdir(cat_path)):
            # Paths are stored relative to xbd_root so the CSVs work on any machine.
            rel = os.path.join(os.path.basename(cfg.crops_256_dir), cat, fname)
            if (m := pat_pre.match(fname)):
                pairs.setdefault(m.group(1), {})["pre"] = rel
            elif (m := pat_post.match(fname)):
                pairs.setdefault(m.group(1), {})["post"] = rel
        for b, d in pairs.items():
            if "pre" in d and "post" in d:
                rows.append({"building_id": b, "pre_path": d["pre"], "post_path": d["post"],
                             "category": cat, "label": CLASS_MAP[cat]})

    df = pd.DataFrame(rows)
    df.to_csv(cfg.index_csv, index=False)
    print(f"  Paired buildings: {len(df)}  -> {cfg.index_csv}")

    train_df, temp_df = train_test_split(df, test_size=1 - cfg.split_train,
                                         stratify=df["label"], random_state=cfg.split_seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.50,
                                       stratify=temp_df["label"], random_state=cfg.split_seed)
    for name, sdf, path in (("train", train_df, cfg.train_csv), ("val", val_df, cfg.val_csv),
                            ("test", test_df, cfg.test_csv)):
        sdf.to_csv(path, index=False)
        c = sdf["label"].value_counts().sort_index()
        print(f"  {name:5s} {len(sdf):7d}  " + "  ".join(f"{c.get(i, 0):7d}" for i in range(4)))


# ─────────────────────────────────────────────────────────────────────────────
def run(cfg, force=False):
    cfg.make_dirs()
    have = lambda p: os.path.exists(p) and not force
    nonempty = lambda d: os.path.isdir(d) and any(os.scandir(d)) and not force

    if all(have(p) for p in (cfg.train_csv, cfg.val_csv, cfg.test_csv)):
        print(f"[prep] Split CSVs already exist in {cfg.xbd_root} — keeping them (use --force to rebuild).")
        return

    print("[prep] 1a class distribution");      class_distribution_report(cfg)
    if nonempty(cfg.crops_dir):
        print(f"[prep] 1b skipped — {cfg.crops_dir} already populated")
    else:
        print("[prep] 1b extract buildings");    extract_buildings(cfg)
    print("[prep] 1c image dimension report");   image_dimensions_report(cfg)
    if nonempty(cfg.crops_256_dir):
        print(f"[prep] 1d skipped — {cfg.crops_256_dir} already populated")
    else:
        print("[prep] 1d resize to 256");         resize_crops(cfg)
    print("[prep] 1e index + split");             build_index_and_split(cfg)

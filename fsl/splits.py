"""
Export the train / validation / test split lists and measure how much the
partitions share source images.

The split itself is made in data_prep.build_index_and_split (building-level,
stratified by class, random_state=42). This step only reads the three index CSVs
and writes, into <output_dir>/splits/:

  {train,val,test}_buildings.csv   building_id, image_id, event, category, label
  {train,val,test}_images.txt      sorted unique xBD source-image IDs in that split
  split_overlap_report.txt         per-split counts, shared images, and the "clean"
                                   subsets whose source image has no training building

Building IDs look like "<event>_<8-digit tile>_id<n>"; the source-image ID is the part
before "_id<n>" and the event is the part before the tile number.
"""
import os
from datetime import datetime

import pandas as pd

from .config import CLASS_NAMES

SPLITS = ("train", "val", "test")


def image_id_of(building_id: str) -> str:
    return building_id.rsplit("_id", 1)[0]


def event_of(image_id: str) -> str:
    return image_id.rsplit("_", 1)[0]


def load_split_tables(cfg):
    paths = {"train": cfg.train_csv, "val": cfg.val_csv, "test": cfg.test_csv}
    tables = {}
    for name, path in paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found; run the 'prep' step first.")
        df = pd.read_csv(path, usecols=["building_id", "category", "label"])
        df["image_id"] = df["building_id"].map(image_id_of)
        df["event"] = df["image_id"].map(event_of)
        tables[name] = df[["building_id", "image_id", "event", "category", "label"]]
    return tables


def _class_counts(df):
    c = df["label"].value_counts()
    return "  ".join(f"{CLASS_NAMES[i]}={int(c.get(i, 0))}" for i in range(4))


def overlap_report(tables):
    imgs = {k: set(v["image_id"]) for k, v in tables.items()}
    evts = {k: set(v["event"]) for k, v in tables.items()}
    all_imgs = imgs["train"] | imgs["val"] | imgs["test"]

    lines = [f"Split overlap report ({datetime.now():%Y-%m-%d %H:%M:%S})", "=" * 72, ""]
    lines.append(f"{'split':6s} {'buildings':>10s} {'images':>8s} {'events':>7s}   per-class buildings")
    for k in SPLITS:
        df = tables[k]
        lines.append(f"{k:6s} {len(df):10d} {len(imgs[k]):8d} {len(evts[k]):7d}   {_class_counts(df)}")
    lines += ["", f"Distinct source images overall : {len(all_imgs)}",
              f"Images in all three partitions : {len(imgs['train'] & imgs['val'] & imgs['test'])}",
              f"Images shared train & val      : {len(imgs['train'] & imgs['val'])}",
              f"Images shared train & test     : {len(imgs['train'] & imgs['test'])}",
              f"Images shared val & test       : {len(imgs['val'] & imgs['test'])}",
              f"Events shared by all partitions: {len(evts['train'] & evts['val'] & evts['test'])}", ""]

    for k in ("val", "test"):
        df = tables[k]
        shared = df["image_id"].isin(imgs["train"])
        clean = df[~shared]
        lines += [f"{k}: {shared.mean() * 100:.1f}% of buildings ({int(shared.sum())}/{len(df)}) come from "
                  f"an image that also has training buildings.",
                  f"  clean {k} subset (image has no training building): {len(clean)} buildings "
                  f"from {clean['image_id'].nunique()} images | {_class_counts(clean)}", ""]
    return "\n".join(lines), {k: tables[k][~tables[k]["image_id"].isin(imgs["train"])] for k in ("val", "test")}


def run(cfg):
    os.makedirs(cfg.splits_dir, exist_ok=True)
    tables = load_split_tables(cfg)
    for name, df in tables.items():
        df.to_csv(os.path.join(cfg.splits_dir, f"{name}_buildings.csv"), index=False)
        with open(os.path.join(cfg.splits_dir, f"{name}_images.txt"), "w") as f:
            f.write("\n".join(sorted(df["image_id"].unique())) + "\n")

    text, clean = overlap_report(tables)
    for k, df in clean.items():
        df.to_csv(os.path.join(cfg.splits_dir, f"{k}_clean_buildings.csv"), index=False)
    with open(os.path.join(cfg.splits_dir, "split_overlap_report.txt"), "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"[splits] lists written to {cfg.splits_dir}")

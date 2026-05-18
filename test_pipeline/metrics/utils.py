import json
import numpy as np
from pathlib import Path

def retrieve_split(split_type, splits_path):
    with open(splits_path, "r") as f:
        splits = json.load(f)
    return set(splits[split_type])

def retrieve_split_dataset(embed_dir, family_idx, split_ids):

    all_embeddings = []
    all_labels = []

    for family_name, label_idx in family_idx.items():
        path = Path(embed_dir) / f"{family_name}_embeddings.npz"

        if not path.exists():
            print(f"Warning: missing file {path.name}")
            continue

        with np.load(path, allow_pickle=True) as data:
            if "embeddings" not in data or "sample_ids" not in data:
                print(f"Warning: {path.name} needs both 'embeddings' and 'sample_ids'")
                continue

            family_emb = data["embeddings"]
            sample_ids = data["sample_ids"]
        mask = np.array([sid in split_ids for sid in sample_ids])

        if not np.any(mask):
            print(f"Warning: no matching samples for {family_name}")
            continue

        selected_emb = family_emb[mask]
        selected_labels = np.full(selected_emb.shape[0], label_idx, dtype=np.int64)

        all_embeddings.append(selected_emb)
        all_labels.append(selected_labels)

    if not all_embeddings:
        raise ValueError("No embeddings found for this split.")

    X = np.concatenate(all_embeddings, axis=0)
    y = np.concatenate(all_labels, axis=0)
    return X, y

def retrieve_split_dataset_with_ids(embed_dir, family_idx, split_ids):

    all_embeddings = []
    all_labels     = []
    all_ids        = []
    print(embed_dir)

    for family_name, label_idx in family_idx.items():
        path = Path(embed_dir) / f"{family_name}_embeddings.npz"

        if not path.exists():
            print(f"Warning: missing file {path.name}")
            continue

        with np.load(path, allow_pickle=True) as data:
            if "embeddings" not in data or "sample_ids" not in data:
                print(f"Warning: {path.name} needs both 'embeddings' and 'sample_ids'")
                continue
            family_emb = data["embeddings"]
            sample_ids = data["sample_ids"]

        mask = np.array([sid in split_ids for sid in sample_ids])
        if not np.any(mask):
            print(f"Warning: no matching samples for {family_name}")
            continue

        selected_emb = family_emb[mask]
        selected_ids = sample_ids[mask]

        sort_order   = np.argsort(selected_ids)
        selected_emb = selected_emb[sort_order]
        selected_ids = selected_ids[sort_order]

        all_embeddings.append(selected_emb)
        all_labels.append(np.full(selected_emb.shape[0], label_idx, dtype=np.int64))
        all_ids.append(selected_ids)

    if not all_embeddings:
        raise ValueError("No embeddings found for this split.")

    X   = np.concatenate(all_embeddings, axis=0)
    y   = np.concatenate(all_labels,     axis=0)
    ids = np.concatenate(all_ids,        axis=0)
    return X, y, ids


def retrieve_synthetic_dataset(synthetic_dir, family_idx):
  
    all_embeddings = []
    all_labels = []

    for family_name, label_idx in family_idx.items():
        path = Path(synthetic_dir) / f"{family_name}_embeddings.npz"

        if not path.exists():
            print(f"Warning: missing file {path.name}")
            continue

        with np.load(path, allow_pickle=True) as data:
            if "embeddings" not in data:
                print(f"Warning: {path.name} missing 'embeddings' key")
                continue
            family_emb = data["embeddings"]

        labels = np.full(family_emb.shape[0], label_idx, dtype=np.int64)
        all_embeddings.append(family_emb)
        all_labels.append(labels)
        print(f"Loaded {family_emb.shape[0]} synthetic embeddings for {family_name}")

    if not all_embeddings:
        raise ValueError("No synthetic embeddings found.")

    X = np.concatenate(all_embeddings, axis=0)
    y = np.concatenate(all_labels, axis=0)
    return X, y

import pickle
from pathlib import Path
from collections import Counter
import numpy as np
import networkx as nx

CANONICAL_DIR = Path("canonical/sequences")

def iter_canonical_samples(canonical_dir:Path=CANONICAL_DIR) -> None:
    for seq_file in sorted(canonical_dir.glob("*.pkl")):
        with open(seq_file, "rb") as f:
            sample = pickle.load(f)
        yield sample

def iter_train_sentences():
    for sample in iter_canonical_samples():
        if sample.get("split") == "train":
            yield sample["tokens"]
            
def load_all_samples():#Didn't really use remove later
    samples = []
    for seq_file in sorted(CANONICAL_DIR.glob("*.pkl")):
        with open(seq_file, "rb") as f:
            samples.append(pickle.load(f))
    return samples

def sample_to_embeddings(tokens, model):
    vecs = [model.wv[t] for t in tokens if t in model.wv] 
    if not vecs:
        return np.zeros(model.vector_size)
    return np.mean(vecs, axis=0).astype(np.float32)

def save_per_family(embeddings_with_meta, output_root):
    family_data = {}

    for item in embeddings_with_meta:
        fam = item["family"]
        family_data.setdefault(fam, {"sample_ids": [], "embeddings": []})
        family_data[fam]["sample_ids"].append(item["sample_id"])
        family_data[fam]["embeddings"].append(item["embedding"])

    output_root.mkdir(parents=True, exist_ok=True)

    for fam, data in family_data.items():
        save_path = output_root / f"{fam}_embeddings.npz"
        np.savez(
            save_path,
            sample_ids=np.array(data["sample_ids"], dtype=object),
            embeddings=np.array(data["embeddings"], dtype=np.float32),
        )
        print(f"Saved {save_path}")
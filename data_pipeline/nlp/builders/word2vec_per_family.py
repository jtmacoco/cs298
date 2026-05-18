import json
from pathlib import Path
from gensim.models import Word2Vec

import pickle
from pathlib import Path
from collections import Counter
import numpy as np
import networkx as nx

from nlp.builders.common import iter_canonical_samples, iter_train_sentences, sample_to_embeddings, save_per_family

MODEL_DIR = Path("nlp/models/word2vec/per_family")
EMBED_DIR = Path("nlp/embeddings/word2vec/per_family")

VECTOR_SIZE = 104
WINDOW      = 5
MIN_COUNT   = 1
WORKERS     = 4
SEED        = 42

def get_unique_families():
    print("Scanning dataset for unique families...")
    families = set()
    for sample in iter_canonical_samples():
        families.add(sample["family"])
    return sorted(list(families))

class FamilySentenceIterable:
    def __init__(self, target_family):
        self.target_family = target_family

    def __iter__(self):
        for sample in iter_canonical_samples():
            if sample["family"] == self.target_family and sample.get("split") == "train":
                yield sample["tokens"]
def main():
    families = get_unique_families()

    for family in families:
        model_dir = MODEL_DIR / family
        embed_dir = EMBED_DIR
        model_dir.mkdir(parents=True, exist_ok=True)
        embed_dir.mkdir(parents=True, exist_ok=True)

        print(f"Training per-family Word2Vec for {family}...")
        model = Word2Vec(
            sentences=FamilySentenceIterable(family),
            vector_size=VECTOR_SIZE,
            window=WINDOW,
            min_count=MIN_COUNT,
            workers=WORKERS,
            seed=SEED,
        )
        model.save(str(model_dir / "word2vec.model"))

        sample_ids = []
        embeddings = []
        for sample in iter_canonical_samples():
            emb = sample_to_embeddings(sample["tokens"], model)
            sample_ids.append(sample["idx"])
            embeddings.append(emb)

        np.savez(
            embed_dir / f"{family}_embeddings.npz",
            sample_ids=np.array(sample_ids, dtype=object),
            embeddings=np.array(embeddings, dtype=np.float32),
        )
        print(f"Saved per-family Word2Vec embeddings for {family}")
if __name__ == "__main__":
    main()


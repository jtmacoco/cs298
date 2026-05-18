"""
Evaluates Word2Vec embedding dimensionality (64, 104, 128) via multiclass
classification F1 score to select the optimal size for generative models.
"""

import numpy as np
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score

from nlp.builders.common import (
    iter_canonical_samples,
    iter_train_sentences,
    sample_to_embeddings,
)

DIMENSIONS = [64, 104, 128]
WINDOW     = 5
MIN_COUNT  = 1
WORKERS    = 4
SEED       = 42


class SentenceIterable:
    def __iter__(self):
        return iter_train_sentences()


def build_dataset(model):
    X_train, y_train = [], []
    X_test,  y_test  = [], []

    for sample in iter_canonical_samples():
        emb = sample_to_embeddings(sample["tokens"], model)
        split = sample.get("split", "train")
        if split == "train":
            X_train.append(emb)
            y_train.append(sample["family"])
        else:
            X_test.append(emb)
            y_test.append(sample["family"])

    return (
        np.array(X_train), np.array(y_train),
        np.array(X_test),  np.array(y_test),
    )


def evaluate_dim(dim: int) -> float:
    print(f"\n[dim={dim}] Training Word2Vec...")
    model = Word2Vec(
        sentences=SentenceIterable(),
        vector_size=dim,
        window=WINDOW,
        min_count=MIN_COUNT,
        workers=WORKERS,
        seed=SEED,
    )

    X_train, y_train, X_test, y_test = build_dataset(model)

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc  = le.transform(y_test)

    clf = LogisticRegression(max_iter=1000, random_state=SEED, n_jobs=-1)
    clf.fit(X_train, y_train_enc)
    y_pred = clf.predict(X_test)

    f1 = f1_score(y_test_enc, y_pred, average="macro")
    print(f"[dim={dim}] Macro F1 = {f1:.4f}")
    return f1


def run() -> dict:
    """Return {dim: macro_f1} for all dimensions. Called by dim_search_all."""
    return {dim: evaluate_dim(dim) for dim in DIMENSIONS}


def main():
    results = run()

    print("\n=== Word2Vec Dimensionality Search Results ===")
    print(f"{'Dim':>6}  {'F1 Score':>10}")
    print("-" * 20)
    for dim, f1 in sorted(results.items()):
        print(f"{dim:>6}  {f1:>10.4f}")

    best_dim = max(results, key=results.get)
    print(f"\nBest dimension: {best_dim} (F1={results[best_dim]:.4f})")
    return best_dim


if __name__ == "__main__":
    main()

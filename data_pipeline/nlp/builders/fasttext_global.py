import json
from pathlib import Path
from gensim.models import FastText

from nlp.builders.common import iter_canonical_samples, iter_train_sentences, sample_to_embeddings, save_per_family

MODEL_DIR = Path("nlp/models/fasttext/global")
EMBED_DIR = Path("nlp/embeddings/fasttext/global")

VECTOR_SIZE = 104
WINDOW      = 5
MIN_COUNT   = 1
WORKERS     = 4
SEED        = 42

class SentenceIterable:
    def __iter__(self):
        return iter_train_sentences()

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EMBED_DIR.mkdir(parents=True, exist_ok=True)
    print("Training global FastText...")
    model = FastText(
        sentences=SentenceIterable(),
        vector_size=VECTOR_SIZE,
        window=WINDOW,
        min_count=MIN_COUNT,
        workers=WORKERS,
        seed=SEED,
    )
    model.save(str(MODEL_DIR / "fasttext.model"))
    outputs = []
    for sample in iter_canonical_samples():
        emb = sample_to_embeddings(sample["tokens"], model)

        outputs.append({
            "sample_id": sample["idx"],
            "family":    sample["family"],
            "embedding": emb,
        })
    save_per_family(outputs, EMBED_DIR)

if __name__ == "__main__":
    main()
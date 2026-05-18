import pickle
import json
from collections import Counter, defaultdict
from pathlib import Path

SEQUENCE_DIR          = Path("canonical/sequences")
GLOBAL_OUTPUT_DIR     = Path("corpora/global")
PER_FAMILY_OUTPUT_DIR = Path("corpora/per_family")

def write_global_corpus_text() -> None:
    GLOBAL_OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)

    with open(GLOBAL_OUTPUT_DIR, "w", encoding="utf-8") as out_f:
        for seq_file in sorted(SEQUENCE_DIR.glob("*.pkl")):
            with open(seq_file, "rb") as f:
                sample = pickle.load(f)

            tokens = sample["tokens"]
            if not tokens:
                continue

            out_f.write(" ".join(tokens) + "\n")

    print(f"Saved text corpus to {OUTPUT_PATH}")

def iter_sequences(sequence_dir:Path) -> None:
    for seq_file in sorted(sequence_dir.glob("*.pkl")):
        with open(seq_file, "rb") as f:
            sample = pickle.load(f)
        yield sample

def build_global_corpora() -> None:
    GLOBAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    token_counter  = Counter()
    sample_count   = 0
    total_tokens   = 0

    for sample in iter_sequences(SEQUENCE_DIR):
        tokens = sample["tokens"]
        if not tokens:
            print("NO TOKENS FOUND: {seq_file}")
            break
        token_counter.update(tokens)

        sample_count += 1
        total_tokens += len(tokens)

    vocab = sorted(token_counter.keys())
    opcode_to_idx = {opcode: idx for idx, opcode in enumerate(vocab)}
    stats = {
        "num_samples": sample_count,
        "vocab_size": len(vocab),
        "total_tokens": total_tokens,
        "avg_tokens_per_sample": total_tokens / sample_count if sample_count else 0.0,
    }

    with open(GLOBAL_OUTPUT_DIR / "opcode_vocab.json", "w", encoding="utf-8") as f:
        json.dump(opcode_to_idx, f, indent=2)

    with open(GLOBAL_OUTPUT_DIR / "token_freq.json", "w", encoding="utf-8") as f:
        json.dump(dict(token_counter), f, indent=2)

    with open(GLOBAL_OUTPUT_DIR / "corpus_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("Built global corpus")
    print(stats)


def build_per_family_corpora() -> None:
    PER_FAMILY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    family_token_counts  = defaultdict(Counter)
    family_sample_counts = defaultdict(int)
    family_sample_tokens = defaultdict(int)

    for sample in iter_sequences(SEQUENCE_DIR):
        family = sample["family"]
        tokens = sample["tokens"]

        if not tokens:
            print("NO TOKENS FOUND: {seq_file}")
            break

        family_dir = PER_FAMILY_OUTPUT_DIR/family
        family_dir.mkdir(parents=True, exist_ok=True)

        corpus_path = family_dir / "corpus.jsonl"
        with open(corpus_path, "a", encoding="utf-8") as out_f:
            out_f.write(json.dumps(sample) + "\n")

        family_token_counts[family].update(tokens)
        family_sample_counts[family] += 1
        family_sample_tokens[family] += len(tokens)
    #print(len(family_sample_counts.keys()))
    for family in family_sample_counts.keys():
        family_dir = PER_FAMILY_OUTPUT_DIR/family
        token_counter = family_token_counts[family]
        
        vocab         = sorted(token_counter.keys())
        opcode_to_idx = {opcode: idx for idx, opcode in enumerate(vocab)}
        stats = {
            "family": family,
            "num_samples": family_sample_counts[family],
            "vocab_size": len(vocab),
            "total_tokens": family_sample_tokens[family],
            "avg_tokens_per_sample": (
                family_sample_tokens[family] / family_sample_counts[family]
                if family_sample_counts[family] else 0.0
            ),
        }
        with open(family_dir / "vocab.json", "w", encoding="utf-8") as f:
            json.dump(opcode_to_idx, f, indent=2)

        with open(family_dir / "token_freq.json", "w", encoding="utf-8") as f:
            json.dump(dict(token_counter), f, indent=2)

        with open(family_dir / "stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

        print(f"Built per-family corpus for {family}: {stats}")

if __name__ == '__main__':
    build_per_family_corpora()
    build_global_corpora()
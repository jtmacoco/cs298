import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path

import yaml

from metrics.utils import (
    retrieve_split,
    retrieve_split_dataset,
    retrieve_split_dataset_with_ids,
    retrieve_synthetic_dataset,
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

SPLITS = Path("/home/jtmacoco/school/data_pipeline/artifacts/splits.json")

NODE2VEC_ROOT = Path("/home/jtmacoco/school/data_pipeline/graph/embeddings/node2vec/freq/scaled")

SYNTHETIC_PATH_KEYS = {
    "wgan_gp":   "conditional_wgan_gp_synthetic_root",
    "diffusion": "conditional_diffusion_synthetic_root",
}

def load_holy_real(embedding_root, family_idx, split_ids):
    graph_x, graph_y, graph_ids = retrieve_split_dataset_with_ids(embedding_root, family_idx, split_ids)
    n2v_x,   n2v_y,   n2v_ids   = retrieve_split_dataset_with_ids(NODE2VEC_ROOT,  family_idx, split_ids)
    assert np.array_equal(graph_ids, n2v_ids), \
        "sample_ids mismatch between graph and node2vec splits"
    assert np.array_equal(graph_y, n2v_y), \
        "Label mismatch between graph and node2vec splits"
    return np.concatenate([graph_x, n2v_x], axis=1), graph_y



def simulate_imbalance(X, y, minority_ratio=0.2, random_state=42):
   
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    majority_n = int(counts.max())
    minority_cap = max(1, int(majority_n * minority_ratio))

    keep_indices = []
    class_counts = {}
    majority_cls = classes[counts.argmax()]
    for cls, cnt in zip(classes, counts):
        idx = np.where(y == cls)[0]
        
        if cls != majority_cls and cnt > minority_cap:
            idx = rng.choice(idx, size=minority_cap, replace=False)
        keep_indices.append(idx)
        class_counts[int(cls)] = len(idx)

    keep = np.concatenate(keep_indices)
    rng.shuffle(keep)
    return X[keep], y[keep], majority_n, class_counts



def augment_minority_classes(X_real, y_real, X_syn, y_syn, target_n, random_state=42):

    rng = np.random.default_rng(random_state)
    X_extra = []
    y_extra = []
    augmentation_log = {}

    for cls in np.unique(y_real):
        real_count = int((y_real == cls).sum())
        deficit = target_n - real_count
        if deficit <= 0:
            augmentation_log[int(cls)] = 0
            continue

        syn_idx = np.where(y_syn == cls)[0]
        if len(syn_idx) == 0:
            print(f"  [augment] No synthetic samples for class {cls} — skipping")
            augmentation_log[int(cls)] = 0
            continue

        n_add = min(deficit, len(syn_idx))
        chosen = rng.choice(syn_idx, size=n_add, replace=False)
        X_extra.append(X_syn[chosen])
        y_extra.append(y_syn[chosen])
        augmentation_log[int(cls)] = n_add

    if X_extra:
        X_aug = np.concatenate([X_real] + X_extra, axis=0)
        y_aug = np.concatenate([y_real] + y_extra, axis=0)
    else:
        X_aug, y_aug = X_real.copy(), y_real.copy()

    return X_aug, y_aug, augmentation_log



def train_rf(X_train, y_train, random_state=42):
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    return rf


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    results = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "F1_Score":  f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall":    recall_score(y_test, y_pred, average="weighted", zero_division=0),
    }
    report = classification_report(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    return results, report, cm



def run_imbalance_experiment(config, config_stem, imbalance_dir, model_key, minority_ratio, holy=False):
   
    family_idx     = config['metadata']['family_to_idx']
    embedding_root = Path(config['paths']['embedding_root']).expanduser().resolve()
    synth_key      = SYNTHETIC_PATH_KEYS[model_key]

    if synth_key not in config['paths']:
        raise KeyError(f"Config '{config_stem}' missing paths.{synth_key}")

    synthetic_data_path = config['paths'][synth_key]

    model_output_dir = imbalance_dir / str(minority_ratio) / model_key
    model_output_dir.mkdir(parents=True, exist_ok=True)

    train_ids = retrieve_split("train", SPLITS)
    test_ids  = retrieve_split("test",  SPLITS)

    print(f"\n  [{model_key}] Loading real train embeddings...")
    if holy:
        X_train_full, y_train_full = load_holy_real(embedding_root, family_idx, train_ids)
    else:
        X_train_full, y_train_full = retrieve_split_dataset(embedding_root, family_idx, train_ids)

    print(f"  [{model_key}] Loading real test embeddings...")
    if holy:
        X_test, y_test = load_holy_real(embedding_root, family_idx, test_ids)
    else:
        X_test, y_test = retrieve_split_dataset(embedding_root, family_idx, test_ids)

    print(f"  [{model_key}] Loading synthetic embeddings...")
    X_syn, y_syn = retrieve_synthetic_dataset(synthetic_data_path, family_idx)

    print(f"  [{model_key}] Simulating class imbalance (minority_ratio={minority_ratio})...")
    X_imb, y_imb, majority_n, class_counts_imb = simulate_imbalance(
        X_train_full, y_train_full, minority_ratio=minority_ratio
    )

    idx_to_family = {v: k for k, v in family_idx.items()}
    print(f"\n  Class counts after downsampling (majority_n={majority_n}):")
    print(f"  {'Class':<20} {'Before':>8}  {'After':>8}")
    classes_full, counts_full = np.unique(y_train_full, return_counts=True)
    for cls, cnt_before in zip(classes_full, counts_full):
        name = idx_to_family.get(int(cls), str(cls))
        print(f"  {name:<20} {cnt_before:>8}  {class_counts_imb.get(int(cls), 0):>8}")

    print(f"\n  [{model_key}] Training BASELINE classifier (imbalanced real only)...")
    baseline_rf = train_rf(X_imb, y_imb)
    baseline_results, baseline_report, baseline_cm = evaluate(baseline_rf, X_test, y_test)

    print(f"  [{model_key}] Augmenting minority classes with synthetic samples...")
    X_aug, y_aug, aug_log = augment_minority_classes(
        X_imb, y_imb, X_syn, y_syn, target_n=majority_n
    )

    classes_aug, counts_aug = np.unique(y_aug, return_counts=True)
    print(f"\n  Class counts after augmentation:")
    print(f"  {'Class':<20} {'Imbalanced':>10}  {'Augmented':>10}  {'Syn Added':>10}")
    for cls, cnt_aug in zip(classes_aug, counts_aug):
        name = idx_to_family.get(int(cls), str(cls))
        cnt_imb = class_counts_imb.get(int(cls), 0)
        syn_added = aug_log.get(int(cls), 0)
        print(f"  {name:<20} {cnt_imb:>10}  {cnt_aug:>10}  {syn_added:>10}")

    print(f"\n  [{model_key}] Training AUGMENTED classifier (imbalanced real + synthetic)...")
    augmented_rf = train_rf(X_aug, y_aug)
    augmented_results, augmented_report, augmented_cm = evaluate(augmented_rf, X_test, y_test)

    print(f"\n  {'Metric':<12} {'Baseline':>10}  {'Augmented':>10}  {'Delta':>10}")
    print(f"  {'-'*12}  {'-'*10}  {'-'*10}  {'-'*10}")
    for metric in ["Accuracy", "F1_Score", "Precision", "Recall"]:
        base_val = baseline_results[metric]
        aug_val  = augmented_results[metric]
        delta    = aug_val - base_val
        sign     = "+" if delta >= 0 else ""
        print(f"  {metric:<12} {base_val:>10.4f}  {aug_val:>10.4f}  {sign}{delta:>9.4f}")

    prefix = f"{config_stem}_{model_key}"

    with open(model_output_dir / f"{prefix}_baseline_results.json", "w") as f:
        json.dump(baseline_results, f, indent=2)
    with open(model_output_dir / f"{prefix}_augmented_results.json", "w") as f:
        json.dump(augmented_results, f, indent=2)

    with open(model_output_dir / f"{prefix}_baseline_report.txt", "w") as f:
        f.write(baseline_report)
    with open(model_output_dir / f"{prefix}_augmented_report.txt", "w") as f:
        f.write(augmented_report)

    np.save(model_output_dir / f"{prefix}_baseline_cm.npy", baseline_cm)
    np.save(model_output_dir / f"{prefix}_augmented_cm.npy", augmented_cm)

    aug_log_serializable = {
        "minority_ratio": minority_ratio,
        "majority_n": majority_n,
        "synthetic_added_per_class": {
            idx_to_family.get(k, str(k)): v for k, v in aug_log.items()
        },
    }
    with open(model_output_dir / f"{prefix}_augmentation_log.json", "w") as f:
        json.dump(aug_log_serializable, f, indent=2)

    comparison = pd.DataFrame([
        {"Condition": "Baseline (imbalanced real)",   **baseline_results},
        {"Condition": "Augmented (real + synthetic)", **augmented_results},
    ])
    comparison.to_csv(model_output_dir / f"{prefix}_comparison_summary.csv", index=False)

    print(f"\n  [{model_key}] Results saved → {model_output_dir}/")
    return baseline_results, augmented_results



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test conditional generative models under class imbalance."
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        required=True,
        help="Space-separated list of config YAML paths",
    )
    parser.add_argument(
        "--model",
        choices=["wgan_gp", "diffusion", "both"],
        default="both",
        help="Which generative model(s) to evaluate (default: both)",
    )
    parser.add_argument(
        "--minority_ratio",
        type=float,
        default=0.2,
        help="Fraction of majority-class size to keep for minority classes "
             "when simulating imbalance (default: 0.2)",
    )
    parser.add_argument(
        "--holy",
        action="store_true",
        help="Concatenate graph + node2vec embeddings (208-dim) for real data",
    )
    args = parser.parse_args()

    model_keys = ["wgan_gp", "diffusion"] if args.model == "both" else [args.model]

    for config_path in args.configs:
        print(f"\n{'='*60}")
        print(f"Imbalance Experiment: {config_path}")
        print(f"{'='*60}")
        try:
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)

            imbalance_dir = Path(config['paths']['imbalance_dir'])
            imbalance_dir.mkdir(parents=True, exist_ok=True)
            config_stem = Path(config_path).stem

            for model_key in model_keys:
                try:
                    baseline_r, augmented_r = run_imbalance_experiment(
                        config, config_stem, imbalance_dir, model_key, args.minority_ratio,
                        holy=args.holy,
                    )
                except Exception as e:
                    print(f"  [{model_key}] FAILED: {e}")

        except Exception as e:
            print(f"Failed to load config {config_path}: {e}")

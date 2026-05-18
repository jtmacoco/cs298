import pandas as pd
import numpy as np
from pathlib import Path
import json
import argparse
import yaml

from metrics.utils import retrieve_split

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

SPLITS = Path("/home/jtmacoco/school/data_pipeline/artifacts/splits.json")

# Keys inside each config's `paths` block for each conditional model
SYNTHETIC_PATH_KEYS = {
    "wgan_gp":   "conditional_wgan_gp_synthetic_root",
    "diffusion": "conditional_diffusion_synthetic_root",
}


# ── Per-family loaders ────────────────────────────────────────────────────────

def _load_family_real(embedding_root: Path, family_name: str, split_ids: set, n2v_root: Path | None = None) -> np.ndarray | None:
    """
    Load real embeddings for a single family, filtered to split_ids.
    If n2v_root is provided (holy mode), concatenates graph + node2vec embeddings.
    Returns None if any required file is missing or has no matching samples.
    """
    def _load_npz(root, name):
        path = root / f"{name}_embeddings.npz"
        if not path.exists():
            print(f"    [real] Missing: {path.name}")
            return None, None
        with np.load(path, allow_pickle=True) as data:
            if "embeddings" not in data or "sample_ids" not in data:
                print(f"    [real] {path.name} needs 'embeddings' and 'sample_ids' keys")
                return None, None
            return data["embeddings"], data["sample_ids"]

    emb, ids = _load_npz(embedding_root, family_name)
    if emb is None:
        return None

    mask = np.array([sid in split_ids for sid in ids])
    if not np.any(mask):
        print(f"    [real] No train-split samples found for {family_name}")
        return None
    emb = emb[mask]

    if n2v_root is not None:
        n2v_emb, n2v_ids = _load_npz(n2v_root, family_name)
        if n2v_emb is None:
            return None
        n2v_mask = np.array([sid in split_ids for sid in n2v_ids])
        n2v_emb  = n2v_emb[n2v_mask]
        emb = np.concatenate([emb, n2v_emb], axis=1)

    return emb


def _load_family_synthetic(synthetic_dir: Path, family_name: str) -> np.ndarray | None:
    """
    Load synthetic embeddings for a single family.
    Returns None if the file is missing.
    """
    path = Path(synthetic_dir) / f"{family_name}_embeddings.npz"
    if not path.exists():
        print(f"    [synth] Missing: {path.name}")
        return None

    with np.load(path, allow_pickle=True) as data:
        if "embeddings" not in data:
            print(f"    [synth] {path.name} missing 'embeddings' key")
            return None
        return data["embeddings"]


# ── Core binary RF ────────────────────────────────────────────────────────────

def run_binary_rf(real_emb: np.ndarray, synth_emb: np.ndarray) -> tuple[dict, str, np.ndarray]:
    """
    Binary RF: Real (0) vs Synthetic (1) for a single family pair.

    A classifier that struggles (~50 % F1) means the synthetic data is
    highly realistic and indistinguishable from real.

    Returns
    -------
    results : dict   — F1, Precision, Recall
    report  : str    — sklearn classification report
    cm      : ndarray — confusion matrix
    """
    X = np.vstack([real_emb, synth_emb])
    y = np.array(
        [0] * len(real_emb) +
        [1] * len(synth_emb)
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, random_state=42
    )

    rf = RandomForestClassifier(
        n_estimators=100,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        random_state=42,
        n_jobs=-1,
    )

    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    results = {
        "F1_Score":  f1_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall":    recall_score(y_test, y_pred),
    }
    report = classification_report(y_test, y_pred, target_names=["Real", "Synthetic"])
    cm = confusion_matrix(y_test, y_pred)

    return results, report, cm


# ── Per-model runner ──────────────────────────────────────────────────────────

N2V_ROOT = Path("/home/jtmacoco/school/data_pipeline/graph/embeddings/node2vec/freq/scaled")


def _run_binary_for_model(config, config_stem, output_dir, model_key, holy=False):
    """
    For each family in the config, run a binary RF comparing:
        family_real_train  vs  family_synthetic (from model_key)

    One RF per family pair — results are printed and saved both
    per-family and as a summary CSV.
    """
    family_idx          = config['metadata']['family_to_idx']
    embedding_root      = Path(config['paths']['embedding_root']).expanduser().resolve()
    synth_path_key      = SYNTHETIC_PATH_KEYS[model_key]

    if synth_path_key not in config['paths']:
        raise KeyError(f"Config '{config_stem}' is missing paths.{synth_path_key}")

    synthetic_data_path = Path(config['paths'][synth_path_key])

    model_output_dir = output_dir / model_key
    model_output_dir.mkdir(parents=True, exist_ok=True)

    # Generators were trained on the train split — compare against the same distribution
    train_ids = retrieve_split("train", SPLITS)
    n2v_root  = N2V_ROOT if holy else None

    summary_rows = []

    print(f"\n  [{model_key}] Running per-family binary RF...")
    print(f"  {'Family':<20} {'F1':>6}  {'Prec':>6}  {'Rec':>6}  {'Real N':>7}  {'Syn N':>7}")
    print(f"  {'-'*20}  {'-'*6}  {'-'*6}  {'-'*6}  {'-'*7}  {'-'*7}")

    for family_name in family_idx:
        X_real = _load_family_real(embedding_root, family_name, train_ids, n2v_root=n2v_root)
        X_syn  = _load_family_synthetic(synthetic_data_path, family_name)

        if X_real is None or X_syn is None:
            print(f"  {family_name:<20}  SKIPPED (missing data)")
            continue

        results, report, cm = run_binary_rf(X_real, X_syn)

        print(
            f"  {family_name:<20} "
            f"{results['F1_Score']:>6.3f}  "
            f"{results['Precision']:>6.3f}  "
            f"{results['Recall']:>6.3f}  "
            f"{len(X_real):>7}  "
            f"{len(X_syn):>7}"
        )

        summary_rows.append({"Family": family_name, **results})

        # ── Per-family saves ───────────────────────────────────────────────
        prefix = f"{config_stem}_binary_{model_key}_{family_name}"

        with open(model_output_dir / f"{prefix}_results.json", "w") as f:
            json.dump({"Family": family_name, **results}, f, indent=2)

        with open(model_output_dir / f"{prefix}_classification_report.txt", "w") as f:
            f.write(f"Family: {family_name}\n\n{report}")

        np.save(model_output_dir / f"{prefix}_confusion_matrix.npy", cm)

    if not summary_rows:
        print(f"  [{model_key}] No families completed — check data paths.")
        return

    # ── Summary across all families ────────────────────────────────────────
    df = pd.DataFrame(summary_rows)
    mean_row = pd.DataFrame([{
        "Family": "MEAN",
        "F1_Score":  df["F1_Score"].mean(),
        "Precision": df["Precision"].mean(),
        "Recall":    df["Recall"].mean(),
    }])
    df_full = pd.concat([df, mean_row], ignore_index=True)

    summary_path = model_output_dir / f"{config_stem}_binary_{model_key}_summary.csv"
    df_full.to_csv(summary_path, index=False)

    print(f"\n  [{model_key}] Mean across {len(summary_rows)} families:")
    print(f"  F1={mean_row['F1_Score'].iloc[0]:.3f}  "
          f"Prec={mean_row['Precision'].iloc[0]:.3f}  "
          f"Rec={mean_row['Recall'].iloc[0]:.3f}")
    print(f"  Summary saved → {model_output_dir}/")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Per-family binary RF: Real (train split) vs Synthetic"
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        required=True,
        help="Space-separated list of config YAML paths",
    )
    # ── swap which conditional model(s) to evaluate here ──────────────────
    parser.add_argument(
        "--model",
        choices=["wgan_gp", "diffusion", "both"],
        default="both",
        help="wgan_gp | diffusion | both  (default: both)",
    )
    # ──────────────────────────────────────────────────────────────────────
    args = parser.parse_args()

    model_keys = ["wgan_gp", "diffusion"] if args.model == "both" else [args.model]

    for config_path in args.configs:
        print(f"\n{'='*60}")
        print(f"Binary Experiment: {config_path}")
        print(f"{'='*60}")
        try:
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)

            output_dir = Path(config['paths']['output_dir'])
            output_dir.mkdir(parents=True, exist_ok=True)
            config_stem = Path(config_path).stem

            for model_key in model_keys:
                try:
                    print(model_key)
                    _run_binary_for_model(config, config_stem, output_dir, model_key)
                except Exception as e:
                    print(f"  [{model_key}] FAILED: {e}")

        except Exception as e:
            print(f"Failed to load config {config_path}: {e}")

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json
import pickle

import argparse
import yaml

from metrics.utils import (
    retrieve_split,
    retrieve_split_dataset,
    retrieve_split_dataset_with_ids,
    retrieve_synthetic_dataset,
)
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

SPLITS = Path("/home/jtmacoco/school/data_pipeline/artifacts/splits.json")
CLASSIFIER_MODEL_DIR = Path("metrics/classifier_models_real")
CLASSIFIER_MODEL_DIR_SYNTH = Path("metrics/classifier_models_synth")

SYNTHETIC_PATH_KEYS = {
    "wgan_gp":   "conditional_wgan_gp_synthetic_root",
    "diffusion": "conditional_diffusion_synthetic_root",
}

NODE2VEC_ROOT = Path("/home/jtmacoco/school/data_pipeline/graph/embeddings/node2vec/freq/scaled")


def load_holy_real(embedding_root, family_idx, split_ids):
    graph_x, graph_y, graph_ids = retrieve_split_dataset_with_ids(embedding_root, family_idx, split_ids)
    n2v_x,   n2v_y,   n2v_ids   = retrieve_split_dataset_with_ids(NODE2VEC_ROOT,  family_idx, split_ids)
    assert np.array_equal(graph_ids, n2v_ids), \
        "sample_ids mismatch between graph and node2vec splits"
    assert np.array_equal(graph_y, n2v_y), \
        "Label mismatch between graph and node2vec splits"
    return np.concatenate([graph_x, n2v_x], axis=1), graph_y

def run_rf_test(real_emb, synth_emb, family_name, config):

    X = np.vstack([real_emb, synth_emb])
    y = np.array([0] * len(real_emb) + [1] * len(synth_emb))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, random_state=42
    )

    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    results = {
        "Family": family_name,
        "F1_Score": f1_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred)
    }
    
    report = classification_report(y_test, y_pred, target_names=["Real", "Synthetic"])
    
    return results, report


def run_tstr_test(train_embeddings, train_labels, test_embeddings, test_labels):

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    
    rf.fit(train_embeddings, train_labels)
    
    y_pred = rf.predict(test_embeddings)
    
    results = {
        "F1_Score": f1_score(test_labels, y_pred, average='weighted'),
        "Accuracy": accuracy_score(test_labels, y_pred),
        "Precision": precision_score(test_labels, y_pred, average='weighted'),
        "Recall": recall_score(test_labels, y_pred, average='weighted')
    }
    
    report = classification_report(test_labels, y_pred)
    
    return results, report

def train_and_save_real_classifier(
    train_embeddings,
    train_labels,
    model_dir,
    model_name="rf_real.joblib",
    n_estimators=100,
    random_state=42,
):

    train_embeddings = np.asarray(train_embeddings)
    train_labels = np.asarray(train_labels)
    if train_embeddings.shape[0] != len(train_labels):
        raise ValueError("train_embeddings and train_labels must have the same number of samples.")

    if len(np.unique(train_labels)) < 2:
        raise ValueError(
            f"train_labels must contain at least 2 classes. Got {np.unique(train_labels)}"
        )

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1
    )

    rf.fit(train_embeddings, train_labels)

    model_path = model_dir / model_name
    joblib.dump(rf, model_path)

    metadata = {
        "model_path": str(model_path),
        "n_estimators": n_estimators,
        "random_state": random_state,
        "num_train_samples": int(train_embeddings.shape[0]),
        "embedding_dim": int(train_embeddings.shape[1]),
        "classes": np.unique(train_labels).tolist(),
    }

    metadata_path = model_dir / f"{Path(model_name).stem}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return model_path, metadata_path


def load_model_and_test_real(model_path, test_embeddings, test_labels):

    test_embeddings = np.asarray(test_embeddings)
    test_labels = np.asarray(test_labels)

    if test_embeddings.shape[0] != len(test_labels):
        raise ValueError("test_embeddings and test_labels must have the same number of samples.")

    model = joblib.load(model_path)
    y_pred = model.predict(test_embeddings)

    results = {
        "F1_Score": f1_score(test_labels, y_pred, average="weighted", zero_division=0),
        "Accuracy": accuracy_score(test_labels, y_pred),
        "Precision": precision_score(test_labels, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(test_labels, y_pred, average="weighted", zero_division=0),
    }

    report = classification_report(test_labels, y_pred, zero_division=0)
    cm = confusion_matrix(test_labels, y_pred)

    return results, report, y_pred, cm

def _run_trts(config, config_stem, output_dir, model_key, holy=False):
    family_idx          = config['metadata']['family_to_idx']
    embedding_root      = Path(config['paths']['embedding_root']).expanduser().resolve()
    synth_key           = SYNTHETIC_PATH_KEYS[model_key]

    if synth_key not in config['paths']:
        raise KeyError(f"Config missing paths.{synth_key}")

    synthetic_data_path = config['paths'][synth_key]
    train_ids = retrieve_split("train", SPLITS)

    print(f"  [{model_key}] RETRIEVING REAL TRAIN DATA")
    if holy:
        X_train, y_train = load_holy_real(embedding_root, family_idx, train_ids)
    else:
        X_train, y_train = retrieve_split_dataset(embedding_root, family_idx, train_ids)

    print(f"  [{model_key}] RETRIEVING SYNTHETIC DATA")
    X_syn, y_syn = retrieve_synthetic_dataset(synthetic_data_path, family_idx)

    model_name = f"{config_stem}_{model_key}_rf_real.joblib"
    print(f"  [{model_key}] TRAINING ON REAL")
    model_path, _ = train_and_save_real_classifier(
        train_embeddings=X_train,
        train_labels=y_train,
        model_dir=CLASSIFIER_MODEL_DIR / model_key,
        model_name=model_name,
        n_estimators=100,
        random_state=42,
    )
    print(f"  [{model_key}] LOADING & TESTING ON SYNTHETIC")
    return load_model_and_test_real(
        model_path=model_path,
        test_embeddings=X_syn,
        test_labels=y_syn,
    )


def _run_tstr(config, config_stem, output_dir, model_key, holy=False):
    family_idx          = config['metadata']['family_to_idx']
    embedding_root      = Path(config['paths']['embedding_root']).expanduser().resolve()
    synth_key           = SYNTHETIC_PATH_KEYS[model_key]

    if synth_key not in config['paths']:
        raise KeyError(f"Config missing paths.{synth_key}")

    synthetic_data_path = config['paths'][synth_key]
    test_ids = retrieve_split("test", SPLITS)

    print(f"  [{model_key}] RETRIEVING SYNTHETIC TRAIN DATA")
    X_syn, y_syn = retrieve_synthetic_dataset(synthetic_data_path, family_idx)

    print(f"  [{model_key}] RETRIEVING REAL TEST DATA")
    if holy:
        X_test, y_test = load_holy_real(embedding_root, family_idx, test_ids)
    else:
        X_test, y_test = retrieve_split_dataset(embedding_root, family_idx, test_ids)

    model_name = f"{config_stem}_{model_key}_rf_synth.joblib"
    print(f"  [{model_key}] TRAINING ON SYNTHETIC")
    model_path, _ = train_and_save_real_classifier(
        train_embeddings=X_syn,
        train_labels=y_syn,
        model_dir=CLASSIFIER_MODEL_DIR_SYNTH / model_key,
        model_name=model_name,
        n_estimators=100,
        random_state=42,
    )
    print(f"  [{model_key}] LOADING & TESTING ON REAL")
    return load_model_and_test_real(
        model_path=model_path,
        test_embeddings=X_test,
        test_labels=y_test,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Config Runner")
    parser.add_argument("--configs",
                        nargs='+',
                        required=True,
                        help="Space-separated list of config paths")
    parser.add_argument("--mode",
                        choices=["trts", "tstr"],
                        default="trts",
                        help="trts = Train Real Test Synthetic (default); "
                             "tstr = Train Synthetic Test Real")
    parser.add_argument("--model",
                        choices=["wgan_gp", "diffusion", "both"],
                        default="both",
                        help="Which generative model(s) to evaluate (default: both)")
    parser.add_argument("--holy",
                        action="store_true",
                        help="Concatenate graph + node2vec embeddings (208-dim) for real data")
    args = parser.parse_args()

    model_keys = ["wgan_gp", "diffusion"] if args.model == "both" else [args.model]

    for config_path in args.configs:
        print(f"\nLaunching Experiment ({args.mode.upper()}): {config_path}")
        try:
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)

            config_stem = Path(config_path).stem

            for model_key in model_keys:
                try:
                    output_dir = Path(f"results/{args.mode.upper()}/rf_classification_{model_key}/{config_stem}")
                    output_dir.mkdir(parents=True, exist_ok=True)

                    if args.mode == "trts":
                        results, report, y_pred, cm = _run_trts(
                            config, config_stem, output_dir, model_key, holy=args.holy
                        )
                    else:
                        results, report, y_pred, cm = _run_tstr(
                            config, config_stem, output_dir, model_key, holy=args.holy
                        )

                    print(f"\n=== Results for {config_stem} | {model_key} ({args.mode.upper()}) ===")
                    print(f"Accuracy : {results['Accuracy']:.4f}")
                    print(f"F1       : {results['F1_Score']:.4f}")
                    print(f"Precision: {results['Precision']:.4f}")
                    print(f"Recall   : {results['Recall']:.4f}")
                    print(f"\nClassification Report:\n{report}")
                    print(f"Confusion Matrix:\n{cm}")

                    results_path = output_dir / f"{config_stem}_{args.mode}_results.json"
                    with open(results_path, "w") as f:
                        json.dump(results, f, indent=2)

                    report_path = output_dir / f"{config_stem}_{args.mode}_classification_report.txt"
                    with open(report_path, "w") as f:
                        f.write(report)

                    cm_path = output_dir / f"{config_stem}_{args.mode}_confusion_matrix.npy"
                    np.save(cm_path, cm)

                    print(f"Results saved to {output_dir}")
                except Exception as e:
                    print(f"  [{model_key}] Failed: {e}")

        except Exception as e:
            print(f"Failed for {config_path}: {e}")


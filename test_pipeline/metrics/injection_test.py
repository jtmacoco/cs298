import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    classification_report,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

from src.models.conditional_diffusion import UNet, LinearNoiseSchedule
from src.models.conditional_wgan_gp import Generator
from metrics.utils import retrieve_split, retrieve_split_dataset_with_ids

SPLITS     = Path("/home/jtmacoco/school/data_pipeline/artifacts/splits.json")
MODEL_BASE = Path("training/runners/trained_models_train_data_better")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



@torch.no_grad()
def sample_diffusion_mixed(
    model, schedule, real_x0, num_samples,
    y_target, y_source, lambda_val, device
):
    model.eval()

    idx = torch.randint(0, real_x0.size(0), (num_samples,), device=device)
    x0  = real_x0[idx].to(device)
    if x0.dim() == 2:
        x0 = x0.unsqueeze(1)

    T_half  = schedule.T // 2
    t_half  = torch.full((num_samples,), T_half - 1, device=device, dtype=torch.long)
    x, _    = schedule.q_sample(x0, t_half)

    for t in reversed(range(T_half)):
        t_tensor   = torch.full((num_samples,), t, device=device, dtype=torch.long)
        eps_target = model(x, t_tensor, y_target)
        eps_source = model(x, t_tensor, y_source)
        eps        = (1.0 - lambda_val) * eps_target + lambda_val * eps_source

        alpha_t     = schedule.alphas[t]
        alpha_bar_t = schedule.alpha_bars[t]
        beta_t      = schedule.betas[t]
        z = torch.randn_like(x) if t > 0 else 0.0

        x = (1.0 / alpha_t.sqrt()) * (
            x - ((1.0 - alpha_t) / (1.0 - alpha_bar_t).sqrt()) * eps
        ) + beta_t.sqrt() * z

    return x.squeeze(1)  # [num_samples, D]


@torch.no_grad()
def sample_wgan_mixed(G, num_samples, target_label_idx, source_label_idx, z_dim, lambda_val, device):
    G.eval()

    noise = torch.randn(num_samples, z_dim, device=device)

    t_labels = torch.full((num_samples,), target_label_idx, dtype=torch.long, device=device)
    s_labels = torch.full((num_samples,), source_label_idx, dtype=torch.long, device=device)

    emb_target = G.label_emb(t_labels)   
    emb_source = G.label_emb(s_labels)   
    blended    = (1.0 - lambda_val) * emb_target + lambda_val * emb_source

    x = torch.cat([noise, blended], dim=1).unsqueeze(-1)  
    x = G.net(x).squeeze(-1)                               
    return G.fc(x)                                         



def mean_cosine_to_centroid(samples, centroid):
    sims = cosine_similarity(samples, centroid.reshape(1, -1))
    return float(sims.mean())


def cosine_sim_injection_shift(baseline_samples, injected_samples, injected_centroid):

    baseline_sim = mean_cosine_to_centroid(baseline_samples, injected_centroid)
    injected_sim = mean_cosine_to_centroid(injected_samples, injected_centroid)
    delta = injected_sim - baseline_sim
    return {
        "baseline_cosine": baseline_sim,
        "injected_cosine": injected_sim,
        "delta":           delta,
        "moved_closer":    bool(delta > 0),
    }


def report_centroid_movement(fake_samples, target_centroid, source_centroid, l_val):
    return {
        "lambda":                l_val,
        "target_centroid_cosine": mean_cosine_to_centroid(fake_samples, target_centroid),
        "source_centroid_cosine": mean_cosine_to_centroid(fake_samples, source_centroid),
    }


def evaluate_real_vs_synthetic_rf(real_emb, synth_emb):
    X = np.vstack([real_emb, synth_emb])
    y = np.array([0] * len(real_emb) + [1] * len(synth_emb))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, stratify=y, random_state=42
    )

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    return {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "F1_Score":  f1_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall":    recall_score(y_test, y_pred),
    }


def train_multiclass_rf(X_real, y_real):

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_real, y_real)
    return rf


def evaluate_multiclass_robustness(
    rf, fake_injected, target_label_idx, source_label_idx, idx_to_family, l_val
):

    y_true  = np.full(len(fake_injected), target_label_idx)
    y_pred  = rf.predict(fake_injected)
    n       = len(y_pred)

    pct_target = float((y_pred == target_label_idx).sum() / n)
    pct_source = float((y_pred == source_label_idx).sum() / n)
    pct_other  = float(((y_pred != target_label_idx) & (y_pred != source_label_idx)).sum() / n)

    report = classification_report(
        y_true, y_pred,
        labels=list(idx_to_family.keys()),
        target_names=list(idx_to_family.values()),
        zero_division=0,
    )

    return {
        "lambda":        l_val,
        "pct_as_target": pct_target,
        "pct_as_source": pct_source,
        "pct_other":     pct_other,
        "weighted_f1":   f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "accuracy":      accuracy_score(y_true, y_pred),
        "report":        report,
    }



def plot_centroid_similarity(df_centroid, target_family, source_family, out_path):
    plt.figure(figsize=(10, 6))
    plt.plot(df_centroid["lambda"], df_centroid["baseline_target_cosine"], marker="o", label="Baseline → Target")
    plt.plot(df_centroid["lambda"], df_centroid["injected_target_cosine"], marker="o", label="Injected → Target")
    plt.plot(df_centroid["lambda"], df_centroid["baseline_source_cosine"], marker="o", label="Baseline → Source")
    plt.plot(df_centroid["lambda"], df_centroid["injected_source_cosine"], marker="o", label="Injected → Source")
    plt.xlabel("Guidance Blend Strength (lambda)")
    plt.ylabel("Mean Cosine Similarity")
    plt.title(f"Centroid Similarity vs Injection Strength\nTarget={target_family}, Source={source_family}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_rf_detectability(df_rf, target_family, source_family, out_path):
    plt.figure(figsize=(10, 6))
    plt.plot(df_rf["lambda"], df_rf["baseline_f1"], marker="o", label="Baseline F1")
    plt.plot(df_rf["lambda"], df_rf["injected_f1"],  marker="o", label="Injected F1")
    plt.xlabel("Guidance Blend Strength (lambda)")
    plt.ylabel("RF F1 Score (Real vs Synthetic)")
    plt.title(f"RF Detectability vs Injection Strength\nTarget={target_family}, Source={source_family}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_injection_success_rate(df_mc, target_family, source_family, out_path):

    plt.figure(figsize=(10, 6))
    plt.plot(df_mc["lambda"], df_mc["pct_as_target"] * 100, marker="o", label=f"% Predicted as {target_family}")
    plt.plot(df_mc["lambda"], df_mc["pct_as_source"] * 100, marker="o", label=f"% Predicted as {source_family}")
    plt.plot(df_mc["lambda"], df_mc["pct_other"]     * 100, marker="o", linestyle="--", label="% Other family")
    plt.axhline(50, color="grey", linestyle=":", linewidth=0.8)
    plt.xlabel("Guidance Blend Strength (lambda)")
    plt.ylabel("% of Injected Samples")
    plt.title(f"Multiclass Classifier: Injection Success Rate\nTarget={target_family}, Source={source_family}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_multiclass_degradation(df_mc, target_family, out_path):

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()
    ax1.plot(df_mc["lambda"], df_mc["weighted_f1"], marker="o", color="tab:blue",  label="Weighted F1")
    ax2.plot(df_mc["lambda"], df_mc["accuracy"],    marker="s", color="tab:orange", label="Accuracy", linestyle="--")
    ax1.set_xlabel("Guidance Blend Strength (lambda)")
    ax1.set_ylabel("Weighted F1",  color="tab:blue")
    ax2.set_ylabel("Accuracy",     color="tab:orange")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:orange")
    plt.title(f"Multiclass Classifier Degradation vs Injection Strength\n(Ground truth = {target_family})")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2)
    ax1.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_tsne_lambda_progression(
    real_target_emb, real_source_emb,
    injected_by_lambda, target_family, source_family, out_path
):

    lambdas    = sorted(injected_by_lambda.keys())
    fake_stack = [injected_by_lambda[l] for l in lambdas]
    sizes      = (
        [len(real_target_emb), len(real_source_emb)]
        + [len(f) for f in fake_stack]
    )

    all_emb = np.vstack([real_target_emb, real_source_emb] + fake_stack)
    n_total = all_emb.shape[0]
    proj    = TSNE(
        n_components=2,
        perplexity=max(5, min(30, n_total - 1)),
        random_state=42,
        init="pca",
        learning_rate="auto",
    ).fit_transform(all_emb)

    splits = np.cumsum(sizes)
    r_tgt  = proj[: splits[0]]
    r_src  = proj[splits[0]: splits[1]]

    plt.figure(figsize=(10, 8))
    plt.scatter(r_tgt[:, 0], r_tgt[:, 1], alpha=0.65, s=18, label=f"Real {target_family}")
    plt.scatter(r_src[:, 0], r_src[:, 1], alpha=0.65, s=18, label=f"Real {source_family}")

    for l_val, start, end in zip(lambdas, splits[1:], splits[2:]):
        pts = proj[start:end]
        plt.scatter(pts[:, 0], pts[:, 1], alpha=0.65, s=18, marker="^", label=f"Fake λ={l_val:.2f}")

    plt.legend()
    plt.title(f"t-SNE: Lambda Progression  {target_family} → {source_family}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_injection_tsne(
    real_target_emb, real_source_emb,
    fake_base_emb, fake_injected_emb,
    target_family, source_family, out_path
):
    all_emb = np.vstack([real_target_emb, real_source_emb, fake_base_emb, fake_injected_emb])
    sizes   = [len(real_target_emb), len(real_source_emb), len(fake_base_emb), len(fake_injected_emb)]
    n_total = all_emb.shape[0]

    proj   = TSNE(
        n_components=2,
        perplexity=max(5, min(30, n_total - 1)),
        random_state=42,
        init="pca",
        learning_rate="auto",
    ).fit_transform(all_emb)

    splits = np.cumsum(sizes)
    r_tgt  = proj[: splits[0]]
    r_src  = proj[splits[0]: splits[1]]
    f_base = proj[splits[1]: splits[2]]
    f_inj  = proj[splits[2]:]

    plt.figure(figsize=(8, 6))
    plt.scatter(r_tgt[:, 0],  r_tgt[:, 1],  alpha=0.65, s=18, label=f"Real {target_family}")
    plt.scatter(r_src[:, 0],  r_src[:, 1],  alpha=0.65, s=18, label=f"Real {source_family}")
    plt.scatter(f_base[:, 0], f_base[:, 1], alpha=0.65, s=18, marker="^", label="Fake λ=0")
    plt.scatter(f_inj[:, 0],  f_inj[:, 1],  alpha=0.65, s=18, marker="^", label="Fake λ=1")
    plt.legend()
    plt.title(f"t-SNE: {target_family} → {source_family}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()



def _emb_type_dir(emb_type):
    return {"frequency": "freq", "probability": "prob", "buckle": "buckle", "global": "global"}[emb_type]


def load_train_embeddings(config, holy=False):

    family_idx     = config['metadata']['family_to_idx']
    embedding_root = Path(config['paths']['embedding_root']).expanduser().resolve()
    emb_type_d     = _emb_type_dir(config['metadata']['type'])
    train_ids      = retrieve_split("train", SPLITS)

    if not holy:
        X, y, _ = retrieve_split_dataset_with_ids(embedding_root, family_idx, train_ids)
        return X, y

    n2v_root = Path("/home/jtmacoco/school/data_pipeline/graph/embeddings/node2vec/freq/scaled")
    graph_x, graph_y, graph_ids = retrieve_split_dataset_with_ids(embedding_root,  family_idx, train_ids)
    n2v_x,   n2v_y,   n2v_ids   = retrieve_split_dataset_with_ids(n2v_root,        family_idx, train_ids)

    assert np.array_equal(graph_ids, n2v_ids), \
        "sample_ids mismatch between graph and node2vec splits"
    assert np.array_equal(graph_y, n2v_y), \
        "Label mismatch between graph and node2vec splits"

    return np.concatenate([graph_x, n2v_x], axis=1), graph_y


def load_diffusion_model(config, combined_dim, holy=False):
    emb_type  = config['metadata']['type']
    embedding_method = config['metadata']['embedding_method']
    model_dir = MODEL_BASE / "conditional_diffusion" / (f"holy/{embedding_method}" if holy else embedding_method)
    model_path = model_dir / f"diffusion_{emb_type}.pt"

    model = UNet(in_channels=1, num_classes=len(config['metadata']['family_to_idx'])).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Loaded diffusion model: {model_path}")
    return model


def load_wgan_model(config, combined_dim, holy=False):
    emb_type       = config['metadata']['type']
    embedding_method = config['metadata']['embedding_method']
    model_dir      = MODEL_BASE / "conditional_wgan_gp" / (f"holy/{embedding_method}" if holy else embedding_method)
    gen_path       = model_dir / f"generator_{emb_type}.pt"

    G = Generator(
        output_dim=combined_dim,
        num_classes=len(config['metadata']['family_to_idx'])
    ).to(device)
    G.load_state_dict(torch.load(gen_path, map_location=device))
    G.eval()
    print(f"Loaded WGAN-GP generator: {gen_path}")
    return G



def run_injection(config, config_stem, injection_dir, model_key, holy,
                  target_family, source_family, lambdas, num_generate):

    family_idx = config['metadata']['family_to_idx']

    if target_family not in family_idx:
        raise ValueError(f"target_family '{target_family}' not in config family_to_idx")
    if source_family not in family_idx:
        raise ValueError(f"source_family '{source_family}' not in config family_to_idx")

    target_label_idx = family_idx[target_family]
    source_label_idx = family_idx[source_family]

    print("Loading train embeddings...")
    X_all, y_all = load_train_embeddings(config, holy=holy)
    combined_dim  = X_all.shape[1]
    print(f"Embedding dim: {combined_dim}")

    real_target_emb = X_all[y_all == target_label_idx]
    real_source_emb = X_all[y_all == source_label_idx]

    target_centroid = real_target_emb.mean(axis=0).astype(np.float32)
    source_centroid = real_source_emb.mean(axis=0).astype(np.float32)

    if model_key == "diffusion":
        model    = load_diffusion_model(config, combined_dim, holy)
        schedule = LinearNoiseSchedule(T=1000, device=device)

        real_x0_target = torch.from_numpy(real_target_emb).float().to(device)
        y_target = torch.full((num_generate,), target_label_idx, dtype=torch.long, device=device)
        y_source = torch.full((num_generate,), source_label_idx, dtype=torch.long, device=device)

        def generate(l_val):
            return sample_diffusion_mixed(
                model, schedule, real_x0_target, num_generate,
                y_target=y_target, y_source=y_source,
                lambda_val=l_val, device=device
            ).cpu().numpy()

    else:  # wgan_gp
        G     = load_wgan_model(config, combined_dim, holy)
        z_dim = 128

        def generate(l_val):
            return sample_wgan_mixed(
                G, num_generate, target_label_idx, source_label_idx,
                z_dim=z_dim, lambda_val=l_val, device=device
            ).cpu().numpy()

    idx_to_family = {v: k for k, v in family_idx.items()}

    print("Training multiclass RF on real data...")
    mc_rf = train_multiclass_rf(X_all, y_all)

    print("Generating baseline samples (λ=0.0)...")
    fake_base           = generate(0.0)
    base_centroid_stats = report_centroid_movement(fake_base, target_centroid, source_centroid, 0.0)
    rf_base             = evaluate_real_vs_synthetic_rf(real_target_emb, fake_base)

    centroid_results  = []
    rf_results        = []
    mc_results        = []
    injected_by_lambda = {}

    for l_val in lambdas:
        print(f"  λ={l_val:.2f} ...")
        fake_injected = generate(l_val)
        injected_by_lambda[l_val] = fake_injected

        inj_stats = report_centroid_movement(fake_injected, target_centroid, source_centroid, l_val)
        centroid_results.append({
            "lambda":                  l_val,
            "baseline_target_cosine":  base_centroid_stats["target_centroid_cosine"],
            "baseline_source_cosine":  base_centroid_stats["source_centroid_cosine"],
            "injected_target_cosine":  inj_stats["target_centroid_cosine"],
            "injected_source_cosine":  inj_stats["source_centroid_cosine"],
            "delta_target": inj_stats["target_centroid_cosine"] - base_centroid_stats["target_centroid_cosine"],
            "delta_source":  inj_stats["source_centroid_cosine"] - base_centroid_stats["source_centroid_cosine"],
        })

        rf_inj = evaluate_real_vs_synthetic_rf(real_target_emb, fake_injected)
        rf_results.append({
            "lambda":       l_val,
            "baseline_f1":  rf_base["F1_Score"],
            "injected_f1":  rf_inj["F1_Score"],
            "injected_acc": rf_inj["Accuracy"],
        })

      
        mc_row = evaluate_multiclass_robustness(
            mc_rf, fake_injected, target_label_idx, source_label_idx,
            idx_to_family, l_val
        )
        mc_results.append({k: v for k, v in mc_row.items() if k != "report"})

        report_path = injection_dir / f"mc_report_lambda{l_val:.2f}.txt"
        with open(report_path, "w") as f:
            f.write(f"Lambda={l_val:.2f}  |  Target={target_family}  Source={source_family}\n\n")
            f.write(mc_row["report"])

    df_centroid = pd.DataFrame(centroid_results)
    df_rf       = pd.DataFrame(rf_results)
    df_mc       = pd.DataFrame(mc_results)

    print(f"\n=== Centroid Movement [{config_stem} | {model_key}] ===")
    print(df_centroid.to_string(index=False))
    print(f"\n=== Binary RF Fidelity ===")
    print(df_rf.to_string(index=False))
    print(f"\n=== Multiclass Robustness ===")
    print(df_mc[["lambda", "pct_as_target", "pct_as_source", "pct_other",
                  "weighted_f1", "accuracy"]].to_string(index=False))

    df_centroid.to_csv(injection_dir / "centroid_results.csv",    index=False)
    df_rf.to_csv(      injection_dir / "rf_results.csv",          index=False)
    df_mc.to_csv(      injection_dir / "multiclass_results.csv",  index=False)

    plot_centroid_similarity(
        df_centroid, target_family, source_family,
        injection_dir / "centroid_similarity.png"
    )
    plot_rf_detectability(
        df_rf, target_family, source_family,
        injection_dir / "rf_detectability.png"
    )
    plot_injection_success_rate(
        df_mc, target_family, source_family,
        injection_dir / "injection_success_rate.png"
    )
    plot_multiclass_degradation(
        df_mc, target_family,
        injection_dir / "multiclass_degradation.png"
    )

    if 1.0 in lambdas:
        plot_injection_tsne(
            real_target_emb=real_target_emb,
            real_source_emb=real_source_emb,
            fake_base_emb=fake_base,
            fake_injected_emb=injected_by_lambda[1.0],
            target_family=target_family,
            source_family=source_family,
            out_path=injection_dir / "tsne_lambda1.png"
        )

    plot_tsne_lambda_progression(
        real_target_emb=real_target_emb,
        real_source_emb=real_source_emb,
        injected_by_lambda=injected_by_lambda,
        target_family=target_family,
        source_family=source_family,
        out_path=injection_dir / "tsne_lambda_progression.png"
    )

    print(f"\nResults saved → {injection_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Injection + Robustness Evaluation")
    parser.add_argument("--configs",       nargs="+", required=True)
    parser.add_argument("--model",         choices=["diffusion", "wgan_gp"], default="diffusion")
    parser.add_argument("--holy",          action="store_true",
                        help="Load holy (graph+node2vec concatenated) models")
    parser.add_argument("--target-family", default="Injector")
    parser.add_argument("--source-family", default="CeeInject")
    parser.add_argument("--lambdas",       nargs="+", type=float,
                        default=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--num-generate",     type=int, default=1000)
    parser.add_argument("--dissimilar-only",  action="store_true",
                        help="Only run dissimilar_families pairs (skip similar_families)")
    # ─────────────────────────────────────────────────────────────────────
    args = parser.parse_args()

    for config_path in args.configs:
        print(f"\n{'='*60}")
        print(f"Injection Test ({args.model}{'  [holy]' if args.holy else ''}): {config_path}")
        print(f"{'='*60}")
        try:
            with open(config_path) as f:
                config = yaml.safe_load(f)

            config_stem  = Path(config_path).stem
            metadata     = config.get('metadata', {})
            paths        = config['paths']

            run_groups = []

            if not args.dissimilar_only:
                similar = metadata.get('similar_families')
                if similar:
                    base = Path(paths['injection_dir']) / args.model
                    run_groups.append((similar, base))
                else:
                    base = Path(paths['injection_dir']) / args.model
                    run_groups.append(([(args.target_family, args.source_family)], base))

            dissimilar = metadata.get('dissimilar_families')
            if dissimilar:
                base = Path(paths['injection_dissimilar_dir']) / args.model
                run_groups.append((dissimilar, base))

            for pairs, base_inj_dir in run_groups:
                for target_family, source_family in [tuple(p) for p in pairs]:
                    pair_label    = f"{target_family}_vs_{source_family}"
                    injection_dir = base_inj_dir / pair_label
                    injection_dir.mkdir(parents=True, exist_ok=True)

                    print(f"\n  Pair: {target_family} → {source_family}  [{base_inj_dir.parent.name}]")
                    run_injection(
                        config=config,
                        config_stem=config_stem,
                        injection_dir=injection_dir,
                        model_key=args.model,
                        holy=args.holy,
                        target_family=target_family,
                        source_family=source_family,
                        lambdas=args.lambdas,
                        num_generate=args.num_generate,
                    )
        except Exception as e:
            import traceback
            print(f"Failed for {config_path}: {e}")
            traceback.print_exc()

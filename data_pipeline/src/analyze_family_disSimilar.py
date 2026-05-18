import itertools
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE




EMBED_DIR = Path("./graph/embeddings/graph2vec/freq/scaled")
#EMBED_DIR = Path("./graph2vec/freq/scaled")
#EMBED_DIR = Path("./nlp/embeddings/word2vec/global/scaled")
IMAGE_DIR = Path("./images")
BOTTOM_K_PAIRS = 5
TSNE_PERPLEXITY = 30
TSNE_RANDOM_STATE = 42



def load_family_embeddings(embed_dir: Path):

    family_data = {}

    for file in sorted(embed_dir.iterdir()):
        if file.is_file() and file.suffix == ".npz":
            with np.load(file, allow_pickle=True) as data:
                if "embeddings" not in data:
                    print(f"[WARN] Missing 'embeddings' in {file.name}")
                    continue

                family_name = file.stem.replace("_embeddings", "")
                family_data[family_name] = {
                    "sample_ids": data["sample_ids"] if "sample_ids" in data else None,
                    "embeddings": data["embeddings"].astype(np.float32),
                }

    if not family_data:
        raise ValueError(f"No valid embedding files found in {embed_dir}")

    return family_data



def compute_family_centroids(family_data):

    centroids = {}
    for family, data in family_data.items():
        emb = data["embeddings"]
        if emb.ndim != 2 or emb.shape[0] == 0:
            raise ValueError(f"Invalid embedding array for {family}: shape={emb.shape}")
        centroids[family] = emb.mean(axis=0)
    return centroids


def compute_dissimilarity_matrix(centroids):
  
    families = sorted(centroids.keys())
    centroid_matrix = np.stack([centroids[f] for f in families], axis=0)
    sim_matrix = cosine_similarity(centroid_matrix)
    dissim_matrix = 1.0 - sim_matrix
    return families, sim_matrix, dissim_matrix


def get_bottom_similar_pairs(families, sim_matrix, bottom_k=5):
   
    pairs = []
    n = len(families)
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((families[i], families[j], float(sim_matrix[i, j])))

    
    pairs.sort(key=lambda x: x[2])
    return pairs[:bottom_k]


def compute_cross_family_sample_dissimilarity(family_a_emb, family_b_emb):

    sim_ab = cosine_similarity(family_a_emb, family_b_emb)
    a_to_b = 1.0 - sim_ab.max(axis=1).mean()
    b_to_a = 1.0 - sim_ab.max(axis=0).mean()
    symmetric_score = (a_to_b + b_to_a) / 2.0
    return float(symmetric_score)


def compute_family_intra_variance(family_data):

    return {
        fam: float(np.mean(np.var(data["embeddings"], axis=0)))
        for fam, data in family_data.items()
    }



def plot_dissimilarity_heatmap(families, dissim_matrix, save_path: Path, title: str):
    plt.figure(figsize=(8, 6))
    im = plt.imshow(dissim_matrix, aspect="auto", cmap="plasma")
    plt.colorbar(im, label="Cosine dissimilarity (1 - cosine_sim)")
    plt.xticks(range(len(families)), families, rotation=45, ha="right")
    plt.yticks(range(len(families)), families)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_tsne_for_pair(family_a, family_b, emb_a, emb_b, save_path: Path, perplexity=30):

    X = np.vstack([emb_a, emb_b])

    max_valid_perplexity = max(5, min(perplexity, X.shape[0] - 1))
    tsne = TSNE(
        n_components=2,
        perplexity=max_valid_perplexity,
        random_state=TSNE_RANDOM_STATE,
        init="pca",
        learning_rate="auto",
    )
    X_2d = tsne.fit_transform(X)

    n_a = emb_a.shape[0]
    X_a = X_2d[:n_a]
    X_b = X_2d[n_a:]

    plt.figure(figsize=(8, 6))
    plt.scatter(X_a[:, 0], X_a[:, 1], alpha=0.65, label=family_a, s=18)
    plt.scatter(X_b[:, 0], X_b[:, 1], alpha=0.65, label=family_b, s=18)
    plt.legend()
    plt.title(f"t-SNE: {family_a} vs {family_b} (most dissimilar)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()



def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    family_data = load_family_embeddings(EMBED_DIR)
    centroids = compute_family_centroids(family_data)
    intra_variance = compute_family_intra_variance(family_data)

    families, sim_matrix, dissim_matrix = compute_dissimilarity_matrix(centroids)

    print("\n=== Family centroid cosine DISSIMILARITY matrix (1 - cosine_sim) ===")
    print("Families:", families)
    print(np.round(dissim_matrix, 4))

    print("\n=== Per-family intra-cluster variance ===")
    for fam, var in sorted(intra_variance.items(), key=lambda x: x[1], reverse=True):
        print(f"  {fam}: {var:.6f}")

    # Save heatmap
    embed_tag = "_".join(EMBED_DIR.parts[-3:]) if len(EMBED_DIR.parts) >= 3 else EMBED_DIR.name
    heatmap_path = IMAGE_DIR / f"{embed_tag}_dissimilarity_heatmap.png"
    plot_dissimilarity_heatmap(
        families,
        dissim_matrix,
        heatmap_path,
        title=f"Family cosine dissimilarity: {EMBED_DIR}",
    )
    print(f"\nSaved heatmap to: {heatmap_path}")

    bottom_pairs = get_bottom_similar_pairs(families, sim_matrix, bottom_k=BOTTOM_K_PAIRS)

    print(f"\n=== Top {BOTTOM_K_PAIRS} most DISSIMILAR family pairs (centroid cosine) ===")
    pair_results = []
    for fam_a, fam_b, sim_score in bottom_pairs:
        dissim_score = 1.0 - sim_score
        nn_dissim = compute_cross_family_sample_dissimilarity(
            family_data[fam_a]["embeddings"],
            family_data[fam_b]["embeddings"],
        )
        pair_results.append((fam_a, fam_b, dissim_score, nn_dissim))
        print(
            f"{fam_a} <-> {fam_b} | "
            f"centroid dissimilarity = {dissim_score:.4f} | "
            f"sample NN dissimilarity = {nn_dissim:.4f}"
        )

    txt_path = IMAGE_DIR / f"{embed_tag}_dissimilarity.txt"
    with open(txt_path, "w") as f:
        f.write("=== Family centroid cosine dissimilarity matrix (1 - cosine_sim) ===\n")
        f.write(f"Families: {families}\n\n")
        header = " " * 20 + "  ".join(f"{fam:>12}" for fam in families) + "\n"
        f.write(header)
        for i, fam_row in enumerate(families):
            row = f"{fam_row:>20}" + "  ".join(f"{dissim_matrix[i, j]:>12.4f}" for j in range(len(families))) + "\n"
            f.write(row)
        f.write("\n=== Per-family intra-cluster variance ===\n")
        for fam, var in sorted(intra_variance.items(), key=lambda x: x[1], reverse=True):
            f.write(f"  {fam}: {var:.6f}\n")
        f.write(f"\n=== Top {BOTTOM_K_PAIRS} most dissimilar family pairs (centroid cosine) ===\n")
        for fam_a, fam_b, dissim_score, nn_dissim in pair_results:
            f.write(f"{fam_a} <-> {fam_b} | centroid dissimilarity = {dissim_score:.4f} | sample NN dissimilarity = {nn_dissim:.4f}\n")
    print(f"\nSaved dissimilarity results to: {txt_path}")

    for fam_a, fam_b, _ in bottom_pairs:
        save_path = IMAGE_DIR / f"tsne_dissim_{fam_a}_vs_{fam_b}.png"
        plot_tsne_for_pair(
            fam_a,
            fam_b,
            family_data[fam_a]["embeddings"],
            family_data[fam_b]["embeddings"],
            save_path=save_path,
            perplexity=TSNE_PERPLEXITY,
        )
        print(f"Saved t-SNE for {fam_a} vs {fam_b}: {save_path}")


if __name__ == "__main__":
    main()

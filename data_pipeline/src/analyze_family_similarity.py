import itertools
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE



EMBED_DIR = Path("./nlp/embeddings/word2vec/global/scaled")
IMAGE_DIR = Path("./images")
TOP_K_PAIRS = 5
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


def compute_cosine_similarity_matrix(centroids):

    families = sorted(centroids.keys())
    centroid_matrix = np.stack([centroids[f] for f in families], axis=0)
    sim_matrix = cosine_similarity(centroid_matrix)
    return families, sim_matrix


def get_top_similar_pairs(families, sim_matrix, top_k=5):

    pairs = []

    n = len(families)
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((families[i], families[j], float(sim_matrix[i, j])))

    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs[:top_k]


def compute_cross_family_sample_similarity(family_a_emb, family_b_emb):

    sim_ab = cosine_similarity(family_a_emb, family_b_emb)
    a_to_b = sim_ab.max(axis=1).mean()
    b_to_a = sim_ab.max(axis=0).mean()
    symmetric_score = (a_to_b + b_to_a) / 2.0
    return float(symmetric_score)



def plot_similarity_heatmap(families, sim_matrix, save_path: Path, title: str):
    plt.figure(figsize=(8, 6))
    plt.imshow(sim_matrix, aspect="auto")
    plt.colorbar(label="Cosine similarity")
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
    plt.title(f"t-SNE: {family_a} vs {family_b}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()



def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    family_data = load_family_embeddings(EMBED_DIR)
    centroids = compute_family_centroids(family_data)

    families, sim_matrix = compute_cosine_similarity_matrix(centroids)

    print("\n=== Family centroid cosine similarity matrix ===")
    print("Families:", families)
    print(np.round(sim_matrix, 4))


    heatmap_path = IMAGE_DIR / f"{EMBED_DIR.parts[-3]}_{EMBED_DIR.parts[-2]}_{EMBED_DIR.parts[-1]}_cosine_heatmap.png"
    plot_similarity_heatmap(
        families,
        sim_matrix,
        heatmap_path,
        title=f"Family cosine similarity: {EMBED_DIR}",
    )
    print(f"\nSaved heatmap to: {heatmap_path}")

    top_pairs = get_top_similar_pairs(families, sim_matrix, top_k=TOP_K_PAIRS)

    print(f"\n=== Top {TOP_K_PAIRS} most similar family pairs (centroid cosine) ===")
    pair_results = []
    for fam_a, fam_b, score in top_pairs:
        nn_score = compute_cross_family_sample_similarity(
            family_data[fam_a]["embeddings"],
            family_data[fam_b]["embeddings"],
        )
        pair_results.append((fam_a, fam_b, score, nn_score))
        print(f"{fam_a} <-> {fam_b} | centroid cosine = {score:.4f} | sample NN cosine = {nn_score:.4f}")

    # Save cosine similarity results to text file
    txt_path = IMAGE_DIR / f"{EMBED_DIR.parts[-3]}_{EMBED_DIR.parts[-2]}_{EMBED_DIR.parts[-1]}_cosine_similarity.txt"
    with open(txt_path, "w") as f:
        f.write("=== Family centroid cosine similarity matrix ===\n")
        f.write(f"Families: {families}\n\n")
        header = " " * 20 + "  ".join(f"{fam:>12}" for fam in families) + "\n"
        f.write(header)
        for i, fam_row in enumerate(families):
            row = f"{fam_row:>20}" + "  ".join(f"{sim_matrix[i, j]:>12.4f}" for j in range(len(families))) + "\n"
            f.write(row)
        f.write(f"\n=== Top {TOP_K_PAIRS} most similar family pairs (centroid cosine) ===\n")
        for fam_a, fam_b, score, nn_score in pair_results:
            f.write(f"{fam_a} <-> {fam_b} | centroid cosine = {score:.4f} | sample NN cosine = {nn_score:.4f}\n")
    print(f"\nSaved cosine similarity results to: {txt_path}")

    # Save t-SNE plots for top pairs
    for fam_a, fam_b, score in top_pairs:
        save_path = IMAGE_DIR / f"tsne_{fam_a}_vs_{fam_b}.png"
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
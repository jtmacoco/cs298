import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from pathlib import Path



def plot_tsne(real_embedding, fake_embedding, family, emb_type, images_dir, save_images=False):
    X = np.vstack([real_embedding, fake_embedding])
    labels = np.array(
        ["Real"] * len(real_embedding) +
        ["Fake"] * len(fake_embedding)
    )

    X = StandardScaler().fit_transform(X)

    tsne = TSNE(
        n_components=2,
        perplexity=50,
        init="pca",
        learning_rate="auto",
        max_iter=1000,
        random_state=42
    )

    X_2d = tsne.fit_transform(X)

    plt.figure(figsize=(8, 6))
    plt.scatter(X_2d[labels=="Real", 0],
                X_2d[labels=="Real", 1],
                color="green", s=8, alpha=0.6, label="Real")

    plt.scatter(X_2d[labels=="Fake", 0],
                X_2d[labels=="Fake", 1],
                color="red", s=30, alpha=0.6, label="Fake")
    plt.legend()
    plt.title(f"Real vs Generated Embeddings {family}_{emb_type}")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.tight_layout()
    if save_images and images_dir:
        plt.savefig(images_dir / f"{family}_tSNE.png")
    plt.show()

def plot_tsne_comparison(
    real_embeddings, 
    fake_embeddings, 
    real_labels, 
    fake_labels, 
    class_mapping, 
    title="Real vs Synthetic Embeddings",
    save_images=False, 
    images_dir=None, 
    png_name=None,
    emb_type="embeddings"
):

    def to_numpy(data):
        if hasattr(data, 'cpu'):
            return data.cpu().numpy()
        return data

    real_emb_np = to_numpy(real_embeddings)
    fake_emb_np = to_numpy(fake_embeddings)
    real_lbl_np = to_numpy(real_labels)
    fake_lbl_np = to_numpy(fake_labels)


    target_classes = np.unique(fake_lbl_np)
    
    filter_mask = np.isin(real_lbl_np, target_classes)
    
    real_emb_np = real_emb_np[filter_mask]
    real_lbl_np = real_lbl_np[filter_mask]
    print("FILTERD_SHAPE REAL:", real_emb_np.shape)
    print("FILTERD_SHAPE FAKE:", fake_emb_np.shape)
 
    reverse_idx = {v: k for k, v in class_mapping.items()}

    X = np.vstack([real_emb_np, fake_emb_np])

    plot_labels = []
    for lbl in real_lbl_np:
        plot_labels.append(f"Real - {reverse_idx[lbl]}")
    for lbl in fake_lbl_np:
        plot_labels.append(f"Synthetic - {reverse_idx[lbl]}")
    plot_labels = np.array(plot_labels)

    X = StandardScaler().fit_transform(X)
    tsne = TSNE(
        n_components=2,
        perplexity=min(30, max(5, (len(X) - 1) // 3)),
        init="pca",
        learning_rate="auto",
        max_iter=1000,
        random_state=42
    )
    X_2d = tsne.fit_transform(X)

    plt.figure(figsize=(10, 8))
    for label in np.unique(plot_labels):
        mask = plot_labels == label
        marker = 'o' if 'Real' in label else 'x'
        plt.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            s=30,
            alpha=0.7,
            label=label,
            marker=marker
        )

    plt.legend()
    plt.title(title)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.tight_layout()

    # 6. Save image if requested
    if save_images and images_dir:
        img_path = Path(images_dir)
        img_path.mkdir(parents=True, exist_ok=True)
        plt.savefig(img_path / f"{png_name}.png")

    plt.show()

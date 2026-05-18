import argparse
import yaml
from utils.conditional_samplers import sample_conditional_diffusion, sample_conditional_wgan_gp
from utils.samplers import sample_diffusion, sample_wgan_gp
from utils.loaders import retrieve_real_dataset, retrieve_embeddings

from src.models.conditional_diffusion import UNet, LinearNoiseSchedule 
from src.models.conditional_wgan_gp import Generator

from plots.tsne import  plot_tsne_comparison, plot_tsne
from pathlib import Path
import os
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
import numpy as np
from metrics.utils import retrieve_split, retrieve_split_dataset, retrieve_split_dataset_with_ids

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SPLITS = Path("/home/jtmacoco/school/data_pipeline/artifacts/splits.json")

NODE2VEC_ROOT = Path("/home/jtmacoco/school/data_pipeline/graph/embeddings/node2vec/freq/scaled")

GRAPH_METHODS = {"graph2vec", "graphsage", "gcn"}


def conditional_diffusion_fake_embeddings(config):

    train_ids = retrieve_split("train", SPLITS)
    embedding_root    = Path(config['paths']['embedding_root']).expanduser()
    family_map        = config['metadata']['family_to_idx']
    emb_type          = config['metadata']['type']
    emb_method        = config['metadata']['embedding_method']
    absolute_path     = embedding_root.resolve()
    model = UNet(in_channels=1,num_classes=len(family_map)).to(device)
    model.eval()

    model_path = f"training/runners/trained_models_train_data_better/conditional_diffusion/{emb_method}/diffusion_{emb_type}.pt"

    synthetic_dir = Path(f"synthetic_data/conditional_diffusion/{emb_method}/{emb_type}/")
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    try:
        model.load_state_dict(torch.load(model_path,map_location=device))
    except Exception as e:
        print(f"Failed to load model:{e}")

    real_x0_tensor, real_y0_tensor = retrieve_split_dataset(absolute_path, family_map, train_ids)

    real_x0_tensor = torch.from_numpy(real_x0_tensor).float()
    real_y_tensor = torch.from_numpy(real_y0_tensor).float()


    families_to_generate = family_map
    expanded_target_labels = []
    for family_name in families_to_generate:
        label_idx = family_map[family_name]
        real_count = (real_y_tensor == label_idx).sum().item()

        if real_count == 0:
            print(f"Warning: No real samples found for {family_name}! Skipping.")
            continue
        expanded_target_labels.extend([family_name] * real_count)

    schedule = LinearNoiseSchedule(T=1000, device=device)

    fake_embeddings_tensor = sample_conditional_diffusion(
                target_labels=expanded_target_labels,
                model=model,
                schedule=schedule,
                real_x0=real_x0_tensor.to(device), # Your real dataset
                real_y=real_y_tensor.to(device),
                class_mapping=family_map,
                device="cuda")
    fake_embeddings_np = fake_embeddings_tensor.cpu().numpy()

    fake_labels = []
    for family_name in expanded_target_labels:
        fake_labels.append(family_map[family_name])
    fake_labels = np.array(fake_labels)

    for family_name, label_idx in family_map.items():
        mask = fake_labels == label_idx
        if mask.sum() == 0:
            continue
        family_embeddings = fake_embeddings_np[mask]
        out_path = synthetic_dir / f"{family_name}_embeddings.npz"
        np.savez(out_path, embeddings=family_embeddings)
        print(f"Saved {family_embeddings.shape[0]} fake embeddings for {family_name} -> {out_path}")

def conditional_wgan_gp_fake_embeddings(config):
    train_ids = retrieve_split("train", SPLITS)
    embedding_root   = Path(config['paths']['embedding_root']).expanduser()
    family_map        = config['metadata']['family_to_idx']
    emb_type = config['metadata']['type']
    emb_method = config['metadata']['embedding_method']
    absolute_path    = embedding_root.resolve()
    G = Generator(num_classes=len(family_map)).to(device)
    gen_path = f"training/runners/trained_models_train_data_better/conditional_wgan_gp/{emb_method}/generator_{emb_type}.pt"

    synthetic_dir = Path(f"synthetic_data/conditional_wgan_gp/{emb_method}/{emb_type}/")
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    G.load_state_dict(torch.load(gen_path, map_location=device))

    z_dim = 128
    real_x0_tensor, real_y0_tensor = retrieve_split_dataset(absolute_path, family_map, train_ids)

    real_x0_tensor = torch.from_numpy(real_x0_tensor).float()
    real_y_tensor = torch.from_numpy(real_y0_tensor).float()

    families_to_generate = family_map

    expanded_target_labels = []
    for family_name in families_to_generate:
        label_idx = family_map[family_name]
        real_count = (real_y_tensor == label_idx).sum().item()
        if real_count == 0:
            print(f"Warning: No real samples found for {family_name}! Skipping.")
            continue
        expanded_target_labels.extend([family_name] * real_count)

    fake_embeddings_np = sample_conditional_wgan_gp(target_labels= expanded_target_labels,
                                                         G=G,
                                                         z_dim=z_dim,
                                                         class_mapping=family_map)
    fake_labels = []
    for family_name in expanded_target_labels:
        fake_labels.append(family_map[family_name])
    fake_labels = np.array(fake_labels)

    # Save one .npz per family
    for family_name, label_idx in family_map.items():
        mask = fake_labels == label_idx
        if mask.sum() == 0:
            continue
        family_embeddings = fake_embeddings_np[mask]
        out_path = synthetic_dir / f"{family_name}_embeddings.npz"
        np.savez(out_path, embeddings=family_embeddings)
        print(f"Saved {family_embeddings.shape[0]} fake embeddings for {family_name} -> {out_path}")



def _load_combined_train_data(config):
  
    train_ids      = retrieve_split("train", SPLITS)
    embedding_root = Path(config['paths']['embedding_root']).expanduser().resolve()
    family_map     = config['metadata']['family_to_idx']

    graph_x, graph_y, graph_ids = retrieve_split_dataset_with_ids(embedding_root, family_map, train_ids)
    n2v_x,   n2v_y,   n2v_ids   = retrieve_split_dataset_with_ids(NODE2VEC_ROOT,   family_map, train_ids)

    assert graph_x.shape[0] == n2v_x.shape[0], \
        f"Sample count mismatch: graph={graph_x.shape[0]}, n2v={n2v_x.shape[0]}"
    assert np.array_equal(graph_ids, n2v_ids), \
        "sample_ids mismatch between graph and node2vec splits"
    assert np.array_equal(graph_y, n2v_y), \
        "Label mismatch between graph and node2vec splits"

    combined_x = np.concatenate([graph_x, n2v_x], axis=1)
    return combined_x, graph_y, combined_x.shape[1]


def conditional_wgan_gp_holy_fake_embeddings(config):
    family_map   = config['metadata']['family_to_idx']
    emb_type     = config['metadata']['type']
    emb_method   = config['metadata']['embedding_method']

    combined_x_np, y_np, combined_dim = _load_combined_train_data(config)

    G = Generator(output_dim=combined_dim, num_classes=len(family_map)).to(device)
    gen_path = (
        f"training/runners/trained_models_train_data_better/"
        f"conditional_wgan_gp/holy/{emb_method}/generator_{emb_type}.pt"
    )
    G.load_state_dict(torch.load(gen_path, map_location=device))

    synthetic_dir = Path(f"synthetic_data/conditional_wgan_gp/holy/{emb_method}/{emb_type}/")
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    real_y_tensor = torch.from_numpy(y_np).float()
    expanded_target_labels = []
    for family_name in family_map:
        label_idx  = family_map[family_name]
        real_count = (real_y_tensor == label_idx).sum().item()
        if real_count == 0:
            print(f"Warning: No real samples found for {family_name}! Skipping.")
            continue
        expanded_target_labels.extend([family_name] * real_count)

    fake_embeddings_np = sample_conditional_wgan_gp(
        target_labels=expanded_target_labels,
        G=G,
        z_dim=128,
        class_mapping=family_map,
    )
    fake_labels = np.array([family_map[n] for n in expanded_target_labels])

    for family_name, label_idx in family_map.items():
        mask = fake_labels == label_idx
        if mask.sum() == 0:
            continue
        family_embeddings = fake_embeddings_np[mask]
        out_path = synthetic_dir / f"{family_name}_embeddings.npz"
        np.savez(out_path, embeddings=family_embeddings)
        print(f"Saved {family_embeddings.shape[0]} holy WGAN-GP embeddings for {family_name} -> {out_path}")


def conditional_diffusion_holy_fake_embeddings(config):
    family_map   = config['metadata']['family_to_idx']
    emb_type     = config['metadata']['type']
    emb_method   = config['metadata']['embedding_method']

    combined_x_np, y_np, combined_dim = _load_combined_train_data(config)

    model = UNet(in_channels=1, num_classes=len(family_map)).to(device)
    model_path = (
        f"training/runners/trained_models_train_data_better/"
        f"conditional_diffusion/holy/{emb_method}/diffusion_{emb_type}.pt"
    )
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except Exception as e:
        print(f"Failed to load holy diffusion model: {e}")
        return
    model.eval()

    synthetic_dir = Path(f"synthetic_data/conditional_diffusion/holy/{emb_method}/{emb_type}/")
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    real_x0_tensor = torch.from_numpy(combined_x_np).float()
    real_y_tensor  = torch.from_numpy(y_np).float()

    expanded_target_labels = []
    for family_name in family_map:
        label_idx  = family_map[family_name]
        real_count = (real_y_tensor == label_idx).sum().item()
        if real_count == 0:
            print(f"Warning: No real samples found for {family_name}! Skipping.")
            continue
        expanded_target_labels.extend([family_name] * real_count)

    schedule = LinearNoiseSchedule(T=1000, device=device)
    fake_embeddings_tensor = sample_conditional_diffusion(
        target_labels=expanded_target_labels,
        model=model,
        schedule=schedule,
        real_x0=real_x0_tensor.to(device),
        real_y=real_y_tensor.to(device),
        class_mapping=family_map,
        device="cuda",
    )
    fake_embeddings_np = fake_embeddings_tensor.cpu().numpy()
    fake_labels = np.array([family_map[n] for n in expanded_target_labels])

    for family_name, label_idx in family_map.items():
        mask = fake_labels == label_idx
        if mask.sum() == 0:
            continue
        family_embeddings = fake_embeddings_np[mask]
        out_path = synthetic_dir / f"{family_name}_embeddings.npz"
        np.savez(out_path, embeddings=family_embeddings)
        print(f"Saved {family_embeddings.shape[0]} holy diffusion embeddings for {family_name} -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Config Runner")
    parser.add_argument("--configs",
                        nargs='+',
                        required=True,
                        help="Space-separated list of config paths")
    parser.add_argument("--holy",
                        action="store_true",
                        help="Generate holy (graph+node2vec) synthetic data instead of regular")
    args = parser.parse_args()
    for config_path in args.configs:
        print(f"Launching Experiment: {config_path}")
        print("-" * 25)
        try:
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)
            if args.holy:
                emb_method = config['metadata']['embedding_method']
                if emb_method not in GRAPH_METHODS:
                    print(f"Skipping holy generation for non-graph method: {emb_method}")
                    continue
                print("GENERATING HOLY DIFFUSION")
                conditional_diffusion_holy_fake_embeddings(config)
                print("FINISHED GENERATING HOLY DIFFUSION")
                print("GENERATING HOLY WGAN-GP")
                conditional_wgan_gp_holy_fake_embeddings(config)
                print("FINISHED GENERATING HOLY WGAN-GP")
            else:
                print("GENERATING DIFFUSION")
                conditional_diffusion_fake_embeddings(config)
                print("FINISHED GENERATING DIFFUSION")
                print("GENERATING WGAN-GP")
                conditional_wgan_gp_fake_embeddings(config)
                print("FINISHED GENERATING WGAN-GP")
        except Exception as e:
            print(f"Failed for {config_path}: {e}")


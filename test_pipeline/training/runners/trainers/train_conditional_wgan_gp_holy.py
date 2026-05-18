import argparse
import yaml
from src.models.conditional_wgan_gp import Generator , Critic, gradient_penalty
from utils.loaders import retrieve_embeddings
from pathlib import Path
import numpy as np
import os
import re
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
import torch.optim as optim
import torch.nn.functional as F
import gc

from metrics.utils import retrieve_split, retrieve_split_dataset_with_ids

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

SPLITS = Path("/home/jtmacoco/school/data_pipeline/artifacts/splits.json")

#Hyperparameters
EMB_SIZE      = 104
BATCH_SIZE    = 64
Z_DIM         = 128
EPOCHS        = 200
CRITIC_STEPS  = 5
GP_WEIGHT     = 10
LR            = 1e-4
BETAS         = (0.5,0.9)
SHUFFLE       = True

def train_wgan_gp(G, C, save_dir, train_loader, emb_type, device):
    gen_path = save_dir /f"generator_{emb_type}.pt"
    critic_path = save_dir /f"critic_{emb_type}.pt"

    g_optimizer = optim.AdamW(G.parameters(), lr=LR, betas=BETAS)
    c_optimizer = optim.AdamW(C.parameters(), lr=LR, betas=BETAS)

    for epoch in range(EPOCHS):
        for emb, labels in train_loader:
            real = emb.to(device)
            labels = labels.to(device)
            batch_size = real.size(0)

            # train critic
            for _ in range(CRITIC_STEPS):
                noise = torch.randn(batch_size, Z_DIM, device=device)
                fake = G(noise,labels).detach()

                real_pred = C(real,labels)
                fake_pred = C(fake,labels)

                c_wass_loss = fake_pred.mean() - real_pred.mean()
                c_gp = gradient_penalty(C, real, fake, labels)
                c_loss = c_wass_loss + GP_WEIGHT * c_gp

                c_optimizer.zero_grad()
                c_loss.backward()
                c_optimizer.step()

            # train generator
            noise = torch.randn(batch_size, Z_DIM, device=device)
            fake = G(noise,labels)
            fake_pred = C(fake,labels)
            g_loss = -fake_pred.mean()

            g_optimizer.zero_grad()
            g_loss.backward()
            g_optimizer.step()

    torch.save(G.state_dict(), gen_path)
    torch.save(C.state_dict(), critic_path)

def create_dataloader(family_idx, embedding_path, batch_size=BATCH_SIZE, shuffle=True):
    all_family_embeddings = retrieve_embeddings(embedding_path)
    
    all_embeddings = []
    all_labels = []
    
    for family_name, label_idx in family_idx.items():
        family_key = f"{family_name}_embeddings"
        
        if family_key in all_family_embeddings:
            family_emb = all_family_embeddings[family_key]['embeddings']
            
            family_labels = np.full(family_emb.shape[0], label_idx)
            
            all_embeddings.append(family_emb)
            all_labels.append(family_labels)
        else:
            print(f"Warning: {family_key} not found in retrieved embeddings.")

    combined_embeddings = np.concatenate(all_embeddings, axis=0)
    combined_labels = np.concatenate(all_labels, axis=0)

    embeddings_tensors = torch.tensor(combined_embeddings, dtype=torch.float32)
    labels_tensors = torch.tensor(combined_labels, dtype=torch.long)

    print("Embeddings shape:", embeddings_tensors.shape)
    print("Labels shape:", labels_tensors.shape)

    dataset = TensorDataset(embeddings_tensors, labels_tensors)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    return dataloader


def train_all(config):
    embedding_root   = Path(config['paths']['embedding_root']).expanduser()
    absolute_path    = embedding_root.resolve()
    emb_type         = config['metadata']['type']
    embedding_method = config['metadata']['embedding_method']
    family_idx       = config['metadata']['family_to_idx']

    if emb_type == "frequency":
        emb_type_dir = "freq"
    elif emb_type == "probability":
        emb_type_dir = "prob"
    elif emb_type == "buckle":
        emb_type_dir = "buckle"
    else:
        print(f"Error emb_type not found")
        return

    node2vec_embedding_root = Path(
        f"/home/jtmacoco/school/data_pipeline/graph/embeddings/node2vec/freq/scaled"
    )
    train_ids = retrieve_split("train", SPLITS)
    
    save_dir = Path(f"training/runners/trained_models_train_data_better/conditional_wgan_gp/holy/{embedding_method}/")
    save_dir.mkdir(parents=True, exist_ok=True)

    if not absolute_path.exists():
        print(f"Error: directory {embedding_root} still does not exists")
        return


   
    graph_x, graph_y, graph_ids = retrieve_split_dataset_with_ids(absolute_path, family_idx, train_ids)

   
    n2v_x, n2v_y, n2v_ids = retrieve_split_dataset_with_ids(node2vec_embedding_root, family_idx, train_ids)

    assert graph_x.shape[0] == n2v_x.shape[0], \
        f"Sample count mismatch: graph={graph_x.shape[0]}, n2v={n2v_x.shape[0]}"
    assert np.array_equal(graph_ids, n2v_ids), \
        "sample_ids mismatch between graph and node2vec splits — cannot safely concatenate features"
    assert np.array_equal(graph_y, n2v_y), \
        "Label mismatch between graph and node2vec splits"

    real_x0_tensor = torch.from_numpy(graph_x).float()
    real_y_tensor  = torch.from_numpy(graph_y).long()   
    n2v_tensor     = torch.from_numpy(n2v_x).float()    

    combined_x_tensor = torch.cat([real_x0_tensor, n2v_tensor], dim=1)

    combined_dim = combined_x_tensor.shape[1]
    print(f"Combined embedding dim: {combined_dim}")  
    dataset      = TensorDataset(combined_x_tensor, real_y_tensor)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=SHUFFLE, drop_last=True)

    G = Generator(output_dim=combined_dim,num_classes=len(family_idx)).to(device)
    C = Critic(op_embedding=combined_dim, num_classes=len(family_idx)).to(device)

    train_wgan_gp(G, C, save_dir, train_loader, emb_type, device)
    del G
    del C
    del train_loader
    gc.collect()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    print("HOLY WGAN_GP")
    parser = argparse.ArgumentParser(description="Multi-Config Runner")
    parser.add_argument("--configs", 
                        nargs='+', 
                        required=True, 
                        help="Space-separated list of config paths")
    args = parser.parse_args()
    for config_path in args.configs:
        print(f"Launching Experiment: {config_path}")
        try:
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)
                train_all(config)

        except Exception as e:
            print(f"Failed for {config_path}: {e}")


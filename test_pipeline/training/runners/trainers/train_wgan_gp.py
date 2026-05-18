import argparse
import yaml
from src.models.wgan_gp import Generator , Critic, gradient_penalty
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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

#Hyperparameters
EMB_SIZE      = 104
BATCH_SIZE    = 64
Z_DIM         = 128
EPOCHS        = 200
CRITIC_STEPS  = 5
GP_WEIGHT     = 10
LR            = 1e-4
BETAS         = (0.5,0.9)

def train_wgan_gp(G, C, save_dir, train_loader, family_name, device):
    save_dir.mkdir(parents=True, exist_ok=True)

    gen_path = save_dir /f"generator_{family_name}.pt"
    critic_path = save_dir /f"critic_{family_name}.pt"

    G = Generator().to(device)
    C = Critic().to(device)

    g_optimizer = optim.AdamW(G.parameters(), lr=LR, betas=BETAS)
    c_optimizer = optim.AdamW(C.parameters(), lr=LR, betas=BETAS)

    for epoch in range(EPOCHS):
        for emb in train_loader:
            real = emb.to(device)
            batch_size = real.shape[0]

            for _ in range(CRITIC_STEPS):
                noise = torch.randn(batch_size, Z_DIM, device=device)
                fake = G(noise).detach()

                real_pred = C(real)
                fake_pred = C(fake)

                c_wass_loss = fake_pred.mean() - real_pred.mean()
                c_gp = gradient_penalty(C, batch_size, real, fake)
                c_loss = c_wass_loss + GP_WEIGHT * c_gp

                c_optimizer.zero_grad()
                c_loss.backward()
                c_optimizer.step()

            noise = torch.randn(batch_size, Z_DIM, device=device)
            fake = G(noise)
            fake_pred = C(fake)
            g_loss = -fake_pred.mean()

            g_optimizer.zero_grad()
            g_loss.backward()
            g_optimizer.step()

    torch.save(G.state_dict(), gen_path)
    torch.save(C.state_dict(), critic_path)

def create_dataloader(family_name, embedding_path):
    all_family_embeddings = retrieve_embeddings(embedding_path)
    family_embedding = family_name + '_embeddings'

    real_embedding = all_family_embeddings[family_embedding]['embeddings']
    embeddings_tensors = torch.tensor(real_embedding,dtype=torch.float32)

    train_loader = DataLoader(embeddings_tensors, batch_size=BATCH_SIZE, shuffle=True)
    return train_loader


def train_all(config):
    embedding_root = Path(config['paths']['embedding_root']).expanduser()
    emb_type = config['metadata']['type']
    embedding_method = config['metadata']['embedding_method']
    absolute_path = embedding_root.resolve()
    save_dir = Path(f"training/runners/trained_models_good/wgan_gp/{embedding_method}/{emb_type}/")
    save_dir.mkdir(parents=True, exist_ok=True)

    if not absolute_path.exists():
        print(f"Error: directory {embedding_root} still does not exists")
        return
    for file in absolute_path.iterdir():
        G = Generator().to(device)
        C = Critic().to(device)
        print(f"Training: {file}")
        family_name = re.match(r"^(.*?)_embeddings", file.name)
        family_name = family_name.group(1)
        if not family_name:
            print(f"Could not parse name {file.name}")

        train_loader = create_dataloader(family_name,absolute_path)

        train_wgan_gp(G, C, save_dir, train_loader, family_name, device)
        del G
        del C
        del train_loader
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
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


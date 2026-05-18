import argparse
import yaml
from src.models.diffusion import UNet, sample_diffusion, LinearNoiseSchedule
from utils.loaders import retrieve_embeddings
from pathlib import Path
import numpy as np
import os
import re
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
import torch.nn.functional as F
import gc


#Hyperparameters
BATCH_SIZE    = 64

# optimization
EMA           = 0.999
LR            = 5e-5
WEIGHT_DECAY  = 1e-4
EPOCHS        = 200
EMB_SIZE      = 104

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

def training_step(model, schedule, x0):
    B = x0.size(0)
    t = torch.randint(0, schedule.T//2, (B,), device=x0.device)

    x_t, eps = schedule.q_sample(x0, t)
    eps_pred = model(x_t, t)

    return F.mse_loss(eps_pred, eps)

def train_diffusion(model, schedule, train_loader, save_path, family_name, epochs=50, lr=5e-5):
    diff_path = save_path/f"diffusion_{family_name}.pt"
    model.train()
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999))

    loss_history = []

    for epoch in range(epochs):
        total_loss = 0.0

        for step, x in enumerate(train_loader, 1):
            x = x.to(device)

            if x.dim() == 2:
                x = x.unsqueeze(1)

            loss = training_step(model, schedule, x)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        epoch_loss = total_loss / len(train_loader)
        loss_history.append(epoch_loss)

        torch.save(model.state_dict(), diff_path)

def create_dataloader(family_name, embedding_path):
    all_family_embeddings = retrieve_embeddings(embedding_path)
    family_embedding = family_name + '_embeddings'

    real_embedding = all_family_embeddings[family_embedding]['embeddings']
    embeddings_tensors = torch.tensor(real_embedding,dtype=torch.float32)

    train_loader = DataLoader(embeddings_tensors, batch_size=BATCH_SIZE, shuffle=True)
    return train_loader


def train_all(config):
    embedding_root = Path(config['paths']['embedding_root']).expanduser()
    absolute_path = embedding_root.resolve()
    embedding_method = config['metadata']['embedding_method']
    emb_type = config['metadata']['type']
    save_dir = Path(f"training/runners/trained_models/diffusion/{embedding_method}/{emb_type}/")
    save_dir.mkdir(parents=True, exist_ok=True)

    if not absolute_path.exists():
        print(f"Error: directory {embedding_root} still does not exists")
        return
    schedule = LinearNoiseSchedule(T=1000, device=device)
    for file in absolute_path.iterdir():
        model = UNet(in_channels=1).to(device)
        print(f"Training: {file}")
        family_name = re.match(r"^(.*?)_embeddings", file.name)
        family_name = family_name.group(1)
        if not family_name:
            print(f"Could not parse name {file.name}")
        train_loader = create_dataloader(family_name,absolute_path)
        train_diffusion(model, schedule, train_loader, save_dir, family_name, epochs=EPOCHS, lr=LR)
        del model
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


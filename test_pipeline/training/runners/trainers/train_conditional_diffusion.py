import argparse
import yaml
from src.models.conditional_diffusion import UNet, sample_conditional_diffusion, LinearNoiseSchedule
from utils.loaders import retrieve_embeddings
from pathlib import Path
import numpy as np
import os
import re
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
import torch.nn.functional as F
import gc

from metrics.utils import retrieve_split, retrieve_split_dataset

SPLITS = Path("/home/jtmacoco/school/data_pipeline/artifacts/splits.json")
#Hyperparameters
BATCH_SIZE    = 64

# optimization
EMA           = 0.999
LR            = 5e-5
WEIGHT_DECAY  = 1e-4
EPOCHS        = 200
EMB_SIZE      = 104
SHUFFLE       = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

def training_step(model, schedule, x0, y=None):
    B = x0.size(0)
    #Paper did T//2
    t = torch.randint(0, schedule.T//2, (B,), device=x0.device)

    x_t, eps = schedule.q_sample(x0, t)
    eps_pred = model(x_t, t, y)  # Pass labels to model

    return F.mse_loss(eps_pred, eps)


def train_diffusion(model, schedule, train_loader, save_dir, emb_type, epochs=50, lr=5e-5):
    diff_path = save_dir/f"diffusion_{emb_type}.pt"

    model.train()
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999))


    for epoch in range(epochs):
        total_loss = 0.0

        for step, batch in enumerate(train_loader, 1):
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                x, y = batch
                x, y = x.to(device), y.to(device)
            else:
                x = batch
                x = x.to(device)
                y = None

            if x.dim() == 2:
                x = x.unsqueeze(1)

            loss = training_step(model, schedule, x, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        epoch_loss = total_loss/len(train_loader)

    torch.save(model.state_dict(), diff_path)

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
    emb_type = config['metadata']['type']
    embedding_method = config['metadata']['embedding_method']
    family_idx       = config['metadata']['family_to_idx']

    train_ids = retrieve_split("train", SPLITS)

    save_dir = Path(f"training/runners/trained_models_train_data_better/conditional_diffusion/{embedding_method}/")
    save_dir.mkdir(parents=True, exist_ok=True)

    if not absolute_path.exists():
        print(f"Error: directory {embedding_root} still does not exists")
        return
    schedule = LinearNoiseSchedule(T=1000, device=device)

    real_x0_tensor, real_y0_tensor = retrieve_split_dataset(absolute_path, family_idx, train_ids)
    real_x0_tensor = torch.from_numpy(real_x0_tensor).float()
    real_y_tensor = torch.from_numpy(real_y0_tensor).long()
    dataset = TensorDataset(real_x0_tensor, real_y_tensor)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=SHUFFLE, drop_last=True)
    print(len(real_x0_tensor),real_x0_tensor.shape)
    print(embedding_root)
    model = UNet(in_channels=1,num_classes=len(family_idx)).to(device)
    train_diffusion(model, schedule, train_loader, save_dir, emb_type, epochs=EPOCHS, lr=LR)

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

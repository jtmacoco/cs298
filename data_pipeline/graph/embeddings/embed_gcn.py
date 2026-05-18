import gc
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool
from torch_geometric.nn.norm import BatchNorm

from graph.embeddings.pyg_common import (
    build_pyg_dataset,
    save_embeddings_by_family,
    CachedPyGDataset,
)



VOCAB_PATH         = Path("corpora/global/opcode_vocab.json")
FAMILY_TO_IDX_PATH = Path("artifacts/family_to_idx.json")

HIDDEN_DIM    = 128
EMBED_DIM     = 104
BATCH_SIZE    = 64
EPOCHS        = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-4
SEED          = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GCNModel(torch.nn.Module):
    def __init__(self, vocab_size, hidden_dim, embed_dim, num_classes, dropout_rate=0.5):
        super().__init__()
        self.dropout_rate = dropout_rate

        self.node_emb = torch.nn.Embedding(vocab_size, hidden_dim)

        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.bn1 = BatchNorm(hidden_dim)

        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.bn2 = BatchNorm(hidden_dim)

        self.conv3 = GCNConv(hidden_dim, embed_dim)
        self.bn3 = BatchNorm(embed_dim)

        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(embed_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=dropout_rate),
            torch.nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x, edge_index, batch, edge_weight=None):
        h = self.node_emb(x.squeeze(-1))

        h1 = self.conv1(h, edge_index, edge_weight=edge_weight)
        h1 = self.bn1(h1)
        h1 = F.relu(h1)
        h1 = F.dropout(h1, p=self.dropout_rate, training=self.training)

        h2 = self.conv2(h1, edge_index, edge_weight=edge_weight)
        h2 = self.bn2(h2)
        h2 = F.relu(h2)
        h2 = F.dropout(h2, p=self.dropout_rate, training=self.training)
        h2 = h2 + h1  # Residual skip connection

        h3 = self.conv3(h2, edge_index, edge_weight=edge_weight)
        h3 = self.bn3(h3)
        graph_emb = global_mean_pool(h3, batch)

        out = self.classifier(graph_emb)
        
        return out, graph_emb

def train_model(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        out, _ = model(
            x=batch.x,
            edge_index=batch.edge_index,
            batch=batch.batch,
            edge_weight=batch.edge_weight,
        )

        loss = F.cross_entropy(out, batch.y.view(-1))
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs

    return total_loss / len(loader.dataset)


@torch.no_grad()
def extract_embeddings(model, loader, device):
    model.eval()

    all_embeddings = []
    metadata = []

    for batch in loader:
        batch = batch.to(device)

        _, graph_emb = model(
            x=batch.x,
            edge_index=batch.edge_index,
            batch=batch.batch,
            edge_weight=batch.edge_weight,
        )

        graph_emb = graph_emb.cpu().numpy().astype(np.float32)
        all_embeddings.append(graph_emb)

        sample_ids = batch.sample_id
        families = batch.family
        graph_paths = batch.graph_path

        for sid, fam, gpath in zip(sample_ids, families, graph_paths):
            metadata.append({
                "sample_id": sid,
                "family": fam,
                "graph_path": gpath,
            })

    return np.vstack(all_embeddings), metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("graph_type", choices=["freq", "prob", "buckle"],
                        help="Graph type to embed (freq, prob, or buckle)")
    args = parser.parse_args()

    graph_root  = Path(f"graph/graphs/{args.graph_type}")
    output_root = Path(f"graph/embeddings/gcn/{args.graph_type}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    PT_CACHE_ROOT = Path(f"graph/embeddings/gcn/{args.graph_type}/pyg_cache/")
    MODEL_ROOT = Path(f"graph/embeddings/gcn/{args.graph_type}")
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)

    dataset, opcode_to_idx, family_to_idx = build_pyg_dataset(
        graph_root=graph_root,
        vocab_path=VOCAB_PATH,
        family_to_idx_path=FAMILY_TO_IDX_PATH,
        pt_cache_root=PT_CACHE_ROOT,
    )

    train_dataset = CachedPyGDataset(PT_CACHE_ROOT, split="train")

    print(f"Total graphs: {len(dataset)}, Train graphs: {len(train_dataset)}")

    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    model = GCNModel(
        vocab_size=len(opcode_to_idx),
        hidden_dim=HIDDEN_DIM,
        embed_dim=EMBED_DIM,
        num_classes=len(family_to_idx),
    ).to(DEVICE)


    model_path = MODEL_ROOT / "gcn_model.pth"
    if not model_path.exists():
        print("Training GCN...")
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )

        for epoch in range(1, EPOCHS + 1):
            loss = train_model(model, loader, optimizer, DEVICE)
            print(f"Epoch {epoch:03d} | Loss: {loss:.4f}")
            
        torch.save(model.state_dict(), model_path)
    else:
        print("Loading saved GCN model...")
        model.load_state_dict(torch.load(model_path, weights_only=True))

    print("Extracting graph embeddings...")
    

    eval_loader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    embeddings, metadata = extract_embeddings(model, eval_loader, DEVICE)

    save_embeddings_by_family(embeddings, metadata, output_root)

    del dataset
    del train_dataset
    del loader
    del eval_loader
    del model
    gc.collect()

if __name__ == "__main__":
    main()
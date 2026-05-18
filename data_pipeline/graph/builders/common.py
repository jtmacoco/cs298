import pickle
from pathlib import Path
from collections import Counter
import numpy as np
import networkx as nx
import torch

CANONICAL_DIR = Path("canonical/sequences")#CHANGE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_GPU = DEVICE.type == "cuda"

def iter_canonical_samples(canonical_dir:Path=CANONICAL_DIR) -> None:
    for seq_file in sorted(canonical_dir.glob("*.pkl")):
        with open(seq_file, "rb") as f:
            sample = pickle.load(f)
        yield sample

def build_frequency_graph(tokens, window_size=1):

    G = nx.DiGraph()
    unique_tokens = list(set(tokens))
    for token in unique_tokens:
        G.add_node(token, feature=token)
    if len(tokens) < 2:
        return G

    token_to_id = {t: i for i, t in enumerate(unique_tokens)}
    n = len(unique_tokens)
    ids = [token_to_id[t] for t in tokens]

    if USE_GPU:
        t_ids = torch.tensor(ids, dtype=torch.int64, device=DEVICE)
        src_parts, dst_parts = [], []
        for w in range(1, window_size + 1):
            src_parts.append(t_ids[:-w])
            dst_parts.append(t_ids[w:])
        src_arr = torch.cat(src_parts)
        dst_arr = torch.cat(dst_parts)
        encoded = src_arr * n + dst_arr
        unique_enc, counts = torch.unique(encoded, return_counts=True)
        unique_enc = unique_enc.cpu().numpy()
        counts = counts.cpu().numpy()
    else:
        ids_np = np.array(ids, dtype=np.int64)
        src_parts, dst_parts = [], []
        for w in range(1, window_size + 1):
            src_parts.append(ids_np[:-w])
            dst_parts.append(ids_np[w:])
        encoded = np.concatenate(src_parts) * n + np.concatenate(dst_parts)
        unique_enc, counts = np.unique(encoded, return_counts=True)

    id_to_token = {i: t for t, i in token_to_id.items()}
    for enc, weight in zip(unique_enc, counts):
        enc = int(enc)
        G.add_edge(id_to_token[enc // n], id_to_token[enc % n], weight=float(weight))

    return G

def build_probability_graphs(tokens, window_size=1):

    G = nx.DiGraph()
    unique_tokens = list(set(tokens))
    for token in unique_tokens:
        G.add_node(token, feature=token)
    if len(tokens) < 2:
        return G

    token_to_id = {t: i for i, t in enumerate(unique_tokens)}
    n = len(unique_tokens)
    ids = [token_to_id[t] for t in tokens]

    if USE_GPU:
        t_ids = torch.tensor(ids, dtype=torch.int64, device=DEVICE)
        src_parts, dst_parts = [], []
        for w in range(1, window_size + 1):
            src_parts.append(t_ids[:-w])
            dst_parts.append(t_ids[w:])
        src_arr = torch.cat(src_parts)
        dst_arr = torch.cat(dst_parts)
        encoded = src_arr * n + dst_arr
        unique_enc, counts = torch.unique(encoded, return_counts=True)
        src_ids = unique_enc // n
        src_totals = torch.bincount(src_arr, minlength=n).float()
        probs = counts.float() / src_totals[src_ids]
        unique_enc = unique_enc.cpu().numpy()
        counts = counts.cpu().numpy()
        probs = probs.cpu().numpy()
    else:
        ids_np = np.array(ids, dtype=np.int64)
        src_parts, dst_parts = [], []
        for w in range(1, window_size + 1):
            src_parts.append(ids_np[:-w])
            dst_parts.append(ids_np[w:])
        src_arr = np.concatenate(src_parts)
        dst_arr = np.concatenate(dst_parts)
        encoded = src_arr * n + dst_arr
        unique_enc, counts = np.unique(encoded, return_counts=True)
        src_ids = unique_enc // n
        src_totals = np.bincount(src_arr, minlength=n).astype(np.float64)
        probs = counts / src_totals[src_ids]

    id_to_token = {i: t for t, i in token_to_id.items()}
    for enc, count, prob in zip(unique_enc, counts, probs):
        enc = int(enc)
        G.add_edge(id_to_token[enc // n], id_to_token[enc % n],
                   weight=float(prob), count=float(count))

    return G

def build_frequency_buckle_graph(tokens, window_size=1):
    G = nx.DiGraph()
    unique_tokens = list(set(tokens))
    for token in unique_tokens:
        G.add_node(token, feature=token,
                   buckle_count=0.0, outgoing_count=0.0, buckle_ratio=0.0)

    if len(tokens) < 2:
        return G

    token_to_id = {t: i for i, t in enumerate(unique_tokens)}
    n = len(unique_tokens)
    ids = [token_to_id[t] for t in tokens]

    if USE_GPU:
        t_ids = torch.tensor(ids, dtype=torch.int64, device=DEVICE)
        src_parts, dst_parts = [], []
        for w in range(1, window_size + 1):
            src_parts.append(t_ids[:-w])
            dst_parts.append(t_ids[w:])
        src_arr = torch.cat(src_parts)
        dst_arr = torch.cat(dst_parts)
        encoded = src_arr * n + dst_arr
        unique_enc, counts = torch.unique(encoded, return_counts=True)
        outgoing_counts = torch.bincount(src_arr, minlength=n).float()
        w1_src = t_ids[:-1]
        w1_dst = t_ids[1:]
        buckle_src = w1_src[w1_src == w1_dst]
        buckle_counts = torch.bincount(buckle_src, minlength=n).float()
        buckle_ratio = torch.where(
            outgoing_counts > 0,
            buckle_counts / outgoing_counts,
            torch.zeros_like(outgoing_counts),
        )
        unique_enc = unique_enc.cpu().numpy()
        counts = counts.cpu().numpy()
        outgoing_counts = outgoing_counts.cpu().numpy()
        buckle_counts = buckle_counts.cpu().numpy()
        buckle_ratio = buckle_ratio.cpu().numpy()
    else:
        ids_np = np.array(ids, dtype=np.int64)
        src_parts, dst_parts = [], []
        for w in range(1, window_size + 1):
            src_parts.append(ids_np[:-w])
            dst_parts.append(ids_np[w:])
        src_arr = np.concatenate(src_parts)
        dst_arr = np.concatenate(dst_parts)
        encoded = src_arr * n + dst_arr
        unique_enc, counts = np.unique(encoded, return_counts=True)
        outgoing_counts = np.bincount(src_arr, minlength=n).astype(np.float32)
        w1_src = ids_np[:-1]
        w1_dst = ids_np[1:]
        buckle_src = w1_src[w1_src == w1_dst]
        buckle_counts = np.bincount(buckle_src, minlength=n).astype(np.float32)
        buckle_ratio = np.where(
            outgoing_counts > 0,
            buckle_counts / outgoing_counts,
            0.0,
        )

    id_to_token = {i: t for t, i in token_to_id.items()}
    for enc, weight in zip(unique_enc, counts):
        enc = int(enc)
        G.add_edge(id_to_token[enc // n], id_to_token[enc % n], weight=float(weight))

    for token, idx in token_to_id.items():
        G.nodes[token]["outgoing_count"] = float(outgoing_counts[idx])
        G.nodes[token]["buckle_count"]   = float(buckle_counts[idx])
        G.nodes[token]["buckle_ratio"]   = float(buckle_ratio[idx])

    return G

def save_graph(G, output_root, graph_type, family, sample_id):
    family_dir = Path(output_root)/graph_type/family
    family_dir.mkdir(parents=True, exist_ok=True)

    save_path = family_dir / f"{sample_id}.gpickle"
    with open(save_path, "wb") as f:
        pickle.dump(G,f)

    return save_path



#!/bin/bash

set -e

echo "[1/4] Embedding with graph2vec PROB, BUCKLE"
python -m graph.embeddings.embed_graph2vec prob
python -m graph.embeddings.embed_graph2vec buckle

echo "[2/4] Embedding with gcn FREQ, PROB, BUCKLE"
python -m graph.embeddings.embed_gcn freq
python -m graph.embeddings.embed_gcn prob
python -m graph.embeddings.embed_gcn buckle

echo "[3/4] Embedding with graphsage FREQ, PROB, BUCKLE"
python -m graph.embeddings.embed_graphsage freq 
python -m graph.embeddings.embed_graphsage prob 
python -m graph.embeddings.embed_graphsage buckle

echo "[4/4] Embedding with node2vec FREQ, PROB, BUCKLE"
python -m graph.embeddings.embed_node2vec freq
python -m graph.embeddings.embed_node2vec prob
python -m graph.embeddings.embed_node2vec buckle

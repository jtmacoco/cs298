#!/bin/bash

set -e

GRAPH_CONFIGS=(
    #configs/graph/graph2vec/graph2vec_freq.yaml
    #configs/graph/graphsage/graphsage_freq.yaml
    #configs/graph/graphsage/graphsage_buckle.yaml
    #configs/graph/graphsage/graphsage_prob.yaml
    #configs/graph/gcn/gcn_freq.yaml
    #configs/graph/gcn/gcn_buckle.yaml
    #configs/graph/gcn/gcn_prob.yaml
    configs/graph/node2vec/node2vec_freq.yaml
)

NLP_CONFIGS=(
    #configs/nlp/word2vec/word2vec_global.yaml
    #configs/nlp/fasttext/fasttext.yaml
)

ALL_CONFIGS=("${GRAPH_CONFIGS[@]}" "${NLP_CONFIGS[@]}")

#echo "=== Starting Training Pipeline ==="
#echo ""

echo "[1/4] Training Conditional Diffusion (regular)..."
python -m training.runners.trainers.train_conditional_diffusion \
    --configs "${ALL_CONFIGS[@]}"

echo "[2/4] Training Conditional WGAN-GP (regular)..."
python -m training.runners.trainers.train_conditional_wgan_gp \
    --configs "${ALL_CONFIGS[@]}"

#echo "[3/4] Training Holy Conditional Diffusion (graph + node2vec)..."
#python -m training.runners.trainers.train_conditional_diffusion_holy \
#    --configs "${GRAPH_CONFIGS[@]}"
#
#echo "[4/4] Training Holy Conditional WGAN-GP (graph + node2vec)..."
#python -m training.runners.trainers.train_conditional_wgan_gp_holy \
#    --configs "${GRAPH_CONFIGS[@]}"
#
#echo ""
echo "=== Training Pipeline Complete ==="
echo ""
echo "=== Starting Synthetic Data Generation ==="

echo "[1/2] Generating regular synthetic data..."
python -m metrics.generate_synthetic_dataset \
    --configs "${ALL_CONFIGS[@]}"

#echo "[2/2] Generating holy synthetic data (graph + node2vec)..."
#python -m metrics.generate_synthetic_dataset \
#    --holy \
#    --configs "${GRAPH_CONFIGS[@]}"
#
echo ""
echo "=== Synthetic Data Generation Complete ==="

#!/bin/bash

set -e

echo "=== Starting Training Pipeline ==="
echo ""

echo "[1/4] Training Conditional Diffusion..."
python -m training.runners.trainers.train_conditional_diffusion --configs \
    configs/graph/graph2vec/graph2vec_buckle.yaml \
    configs/graph/graphsage/graphsage_freq.yaml \
    configs/graph/graphsage/graphsage_buckle.yaml \
    configs/graph/graphsage/graphsage_prob.yaml \
    configs/graph/gcn/gcn_freq.yaml \
    configs/graph/gcn/gcn_buckle.yaml \
    configs/graph/gcn/gcn_prob.yaml \
    configs/nlp/word2vec/word2vec_global.yaml \
    configs/nlp/fasttext/fasttext.yaml

echo ""
echo "[2/4] Training Diffusion..."
python -m training.runners.trainers.train_diffusion --configs \
    configs/graph/graph2vec/graph2vec_freq.yaml \
    configs/graph/graphsage/graphsage_freq.yaml \
    configs/graph/graphsage/graphsage_buckle.yaml \
    configs/graph/graphsage/graphsage_prob.yaml \
    configs/graph/gcn/gcn_freq.yaml \
    configs/graph/gcn/gcn_buckle.yaml \
    configs/graph/gcn/gcn_prob.yaml \
    configs/nlp/word2vec/word2vec_global.yaml \
    configs/nlp/fasttext/fasttext.yaml

echo ""
echo "[3/4] Training WGAN-GP..."
python -m training.runners.trainers.train_wgan_gp --configs \
    configs/graph/graph2vec/graph2vec_freq.yaml \
    configs/graph/graphsage/graphsage_freq.yaml \
    configs/graph/graphsage/graphsage_buckle.yaml \
    configs/graph/graphsage/graphsage_prob.yaml \
    configs/graph/gcn/gcn_freq.yaml \
    configs/graph/gcn/gcn_buckle.yaml \
    configs/graph/gcn/gcn_prob.yaml\
    configs/nlp/word2vec/word2vec_global.yaml \
    configs/nlp/fasttext/fasttext.yaml


echo "[4/4] Training Conditional WGAN-GP..."
python -m training.runners.trainers.train_conditional_wgan_gp --configs \
    configs/nlp/word2vec/word2vec_global.yaml \
    configs/nlp/fasttext/fasttext.yaml


echo ""
echo "=== Training Pipeline Complete ==="

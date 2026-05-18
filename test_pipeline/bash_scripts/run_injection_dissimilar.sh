#!/bin/bash

set -e

GRAPH_CONFIGS=(
    configs/graph/graph2vec/graph2vec_freq.yaml
    configs/graph/graphsage/graphsage_freq.yaml
    configs/graph/graphsage/graphsage_buckle.yaml
    configs/graph/graphsage/graphsage_prob.yaml
    configs/graph/gcn/gcn_freq.yaml
    configs/graph/gcn/gcn_buckle.yaml
    configs/graph/gcn/gcn_prob.yaml
)

NLP_CONFIGS=(
    configs/nlp/word2vec/word2vec_global.yaml
    configs/nlp/fasttext/fasttext.yaml
)

ALL_CONFIGS=("${GRAPH_CONFIGS[@]}" "${NLP_CONFIGS[@]}")

for MODEL in diffusion wgan_gp; do
    echo ""
    echo "========================================"
    echo "Running dissimilar injection tests: model=${MODEL}"
    echo "========================================"

    for CONFIG in "${ALL_CONFIGS[@]}"; do
        echo ""
        echo "  Config: ${CONFIG}"
        python -m metrics.injection_test \
            --configs "${CONFIG}" \
            --model "${MODEL}" \
            --dissimilar-only
    done
done

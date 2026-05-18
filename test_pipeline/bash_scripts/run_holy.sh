#!/bin/bash

set -e


HOLY_CONFIGS=(
    configs/holy/gcn/gcn_holy_freq.yaml
    configs/holy/gcn/gcn_holy_prob.yaml
    configs/holy/gcn/gcn_holy_buckle.yaml
    configs/holy/graphsage/graphsage_holy_freq.yaml
    configs/holy/graphsage/graphsage_holy_prob.yaml
    configs/holy/graphsage/graphsage_holy_buckle.yaml
    configs/holy/graph2vec/graph2vec_holy_freq.yaml
)

START=$(date +%s)
echo "========================================"
echo " Holy Evaluation Pipeline"
echo " $(date)"
echo "========================================"

echo ""
echo "[1/4] Classification — Train Real, Test Synthetic (TRTS, diffusion + wgan_gp) ..."
python -m metrics.classification \
    --configs "${HOLY_CONFIGS[@]}" \
    --mode trts \
    --model both \
    --holy
echo "      TRTS done."

echo ""
echo "[2/4] Classification — Train Synthetic, Test Real (TSTR, diffusion + wgan_gp) ..."
python -m metrics.classification \
    --configs "${HOLY_CONFIGS[@]}" \
    --mode tstr \
    --model both \
    --holy
echo "      TSTR done."

echo ""
echo "[3/4] Imbalance augmentation test ..."
python -m metrics.imbalance \
    --configs "${HOLY_CONFIGS[@]}" \
    --model both \
    --holy
echo "      Imbalance done."

echo ""
echo "[4/4] Injection + robustness test (diffusion, --holy) ..."
for CONFIG in "${HOLY_CONFIGS[@]}"; do
    echo ""
    echo "  Config: ${CONFIG}"
    python -m metrics.injection_test \
        --configs "${CONFIG}" \
        --model diffusion \
        --holy
done
echo "      Injection done."

END=$(date +%s)
ELAPSED=$(( END - START ))
echo ""
echo "========================================"
echo " Holy Evaluation Pipeline Complete"
echo " Elapsed: $(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s"
echo "========================================"

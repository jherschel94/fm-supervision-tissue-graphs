#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
for step in 01_build_graphs 02_frozen_uni 03_tan 04_resnet18 05_fill_ablation 06_cross_task 07_evaluate; do
  bash "scripts/$step.sh" || { echo "!!! $step failed"; exit 1; }
done

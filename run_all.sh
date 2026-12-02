#!/bin/bash
set -e

echo "=== [1/13] Generating config-disjoint datasets ==="
python3 create_expanded_dataset.py

echo "=== [2/13] Checking split leakage (CPU) ==="
python3 check_split_leakage.py

echo "=== [3/13] Full-model accuracy on test, paraphrase and OOD suites ==="
python3 calculate_accuracy.py

echo "=== [4/13] EAP-IG attribution on the discovery split ==="
python3 run_eap_ig.py

echo "=== [5/13] k* on validation + cross-task recovery on test ==="
python3 cross_task_faithfulness.py

echo "=== [6/13] Circuit overlap with matched null (CPU) ==="
python3 circuit_overlap_iou.py

echo "=== [7/13] Edges shared by all tasks (CPU) ==="
python3 intersection_circuit_analysis.py

echo "=== [8/13] Edge-level interventions ==="
python3 edge_level_interventions.py

echo "=== [9/13] Edge attribution heatmaps ==="
python3 edge_attribution_heatmap.py

echo "=== [10/13] Layer-wise activation patching (both directions) ==="
python3 causal_validation_mlps.py

echo "=== [11/13] EAP vs EAP-IG comparison ==="
python3 compare_eap_methods.py

echo "=== [12/13] Minimal-pair tokenization check ==="
python3 check_minimal_pair_tokenization.py

echo "=== [13/13] Minimal-pair lexical control ==="
python3 lexical_control_analysis.py
# Faithful Subnetwork Extraction for Elementary Relational and Arithmetic Operations in Transformers

This repository contains the pipeline for finding and testing circuits for four controlled numerical tasks in four open-weight language models, along with the outputs reported in our TMLR paper. The pipeline consists of five main components:

- Dataset Construction
- Edge Attribution
- Circuit Selection and Evaluation
- Controls and Analyses
- Lexical Control

The four tasks are:

| Task | Example prompt | Target |
|---|---|---|
| `comparison` | `Event A has a 28% probability. Event B is the complement of A, with a 72% probability. The more likely event is Event` | ` A` / ` B` |
| `logic` | `Boolean expression: (72 > 21). Result:` | ` True` / ` False` |
| `complement` | `Using the complement rule: If P(A) = 0.83, then P(not A) = 1.0 - 0.83 = 0.` | first digit after the decimal point |
| `summation` | `We sum the disjoint probabilities: 0.59 + 0.02 = 0.` | first digit after the decimal point |

The four models are `google/gemma-3-4b-pt`, `google/gemma-3-12b-pt`, `mistralai/Mistral-7B-v0.1`, and `Qwen/Qwen3-8B`.

## Setup

Install the required dependencies:

```bash
pip install torch transformer_lens transformers huggingface_hub pandas numpy scipy matplotlib seaborn
pip install git+https://github.com/hannamw/EAP-IG.git
```

Set your Hugging Face access token as an environment variable. The Gemma models are gated, so the token needs permission to download them. `config.py` reads the token from the environment and also lists the models and tasks used by every script.

```bash
export HF_TOKEN=your_token_here
```

Run every script from the top level of the repository with `PYTHONPATH` set, so the scripts in `code/` can find `config.py`:

```bash
export PYTHONPATH=.
```

## Pipeline Components

### 1. Dataset Construction

#### 1.1 Build the Datasets (`create_expanded_dataset.py`)

This script builds clean and corrupted prompt pairs for each task and splits number configurations into discovery, validation, and test sets.

Usage:

```bash
python code/create_expanded_dataset.py
```

The script will:

- Build clean and corrupted prompt pairs for all four tasks
- Assign each number configuration to exactly one of the discovery, validation, and test splits
- Build the paraphrase set and the numerical out-of-distribution set

#### 1.2 Check for Split Leakage (`check_split_leakage.py`)

This script checks that no prompt appears in more than one split. It only reads saved files and runs on CPU.

Usage:

```bash
python code/check_split_leakage.py
```

#### 1.3 Full-Model Accuracy (`calculate_accuracy.py`)

This script measures each model's accuracy on the test, paraphrase, and out-of-distribution sets.

Usage:

```bash
python code/calculate_accuracy.py
```

### 2. Edge Attribution (`run_eap_ig.py`)

This script scores every edge of each model's computational graph with Edge Attribution Patching with Integrated Gradients (EAP-IG) on the discovery split.

Usage:

```bash
python code/run_eap_ig.py
```

The script will:

- Load each model in bfloat16
- Score every edge on the discovery split of each task
- Save the scored graphs as `.pt` files

### 3. Circuit Selection and Evaluation (`cross_task_faithfulness.py`)

This script selects a circuit for each model and task and evaluates it on the test split of every task.

Note: Before running this script, make sure you have run `run_eap_ig.py` first, since it reads the saved graphs.

Usage:

```bash
python code/cross_task_faithfulness.py
```

The script will:

- Build circuits at each tested edge budget with a greedy search followed by pruning
- Choose $k^*$ as the smallest tested budget that reaches a normalized recovery of 0.85 on the validation split
- Evaluate each selected circuit on the test split of every task, with bootstrap confidence intervals

### 4. Controls and Analyses

#### 4.1 Circuit Overlap (`circuit_overlap_iou.py`, `intersection_circuit_analysis.py`)

These scripts compare circuits across tasks. They only read saved files and run on CPU.

Usage:

```bash
python code/circuit_overlap_iou.py
python code/intersection_circuit_analysis.py
```

The scripts will:

- Compute node and edge IoU and recall between task circuits, compared against a matched null
- Find the edges shared by all task circuits

#### 4.2 Edge-Level Interventions (`edge_level_interventions.py`)

This script tests the selected circuits against random circuits of the same size, removes individual edges, and runs the same-answer control.

Usage:

```bash
python code/edge_level_interventions.py
```

#### 4.3 Layer-Wise Analyses (`edge_attribution_heatmap.py`, `causal_validation_mlps.py`)

The first script sums edge scores by layer and runs on CPU. The second runs layer-wise activation patching in both directions.

Usage:

```bash
python code/edge_attribution_heatmap.py
python code/causal_validation_mlps.py
```

#### 4.4 Attribution Method Comparison (`compare_eap_methods.py`)

This script compares one-step EAP against EAP-IG at 5, 10, and 20 integration steps.

Usage:

```bash
python code/compare_eap_methods.py
```

### 5. Lexical Control (`check_minimal_pair_tokenization.py`, `lexical_control_analysis.py`)

These scripts check how the minimal pairs are tokenized and then run the minimal-pair lexical control.

Usage:

```bash
python code/check_minimal_pair_tokenization.py
python code/lexical_control_analysis.py
```

### Running Everything

`run_all.sh` runs all thirteen steps above in order. Each script writes its outputs to the current folder, and later scripts read the files that earlier ones produce. Steps marked CPU only read saved files, and the other steps load the models and need a GPU. Our experiments ran in bfloat16 on NVIDIA H100 GPUs.

To rerun a single later step without starting over, copy the files it reads from the folders below into the working folder first. For example, `circuit_overlap_iou.py` needs the EAP-IG graphs in `results/` and the $k^*$ values in `calibration/`.

## Directory Structure

```
.
├── code/                # All pipeline scripts, plus circuit_utils.py with shared helpers
├── data/                # Generated prompt pairs for every split
├── calibration/
│   ├── circuit_selection_{model}.csv    # Budget sweep for each task
│   └── optimal_thresholds_{model}.json  # Selected k* for each task
├── results/             # EAP-IG graphs (.pt), result tables (.csv), and figures (.png)
├── audits/
│   ├── split_leakage_report.csv                # Output of check_split_leakage.py
│   └── minimal_pair_tokenization_report.csv    # Output of check_minimal_pair_tokenization.py
├── config.py            # Models, tasks, and the Hugging Face token read from the environment
└── run_all.sh           # Runs the full pipeline in order
```

## Output Format

The two files in `calibration/` for each model define every circuit reported in the paper.

- `circuit_selection_{model}.csv` lists each budget tried, with the circuit's size after pruning and its validation recovery.
- `optimal_thresholds_{model}.json` gives the selected $k^*$ for each task.

Because pruning removes edges that do not lie on a path from the input to the logits, a final circuit can contain fewer edges than its budget.

## Analysis Results

Circuits are scored by normalized recovery, which measures how much of the full model's logit difference a circuit restores relative to the corrupted run:

$$
\mathrm{Recovery}(G) = \frac{\Delta(G) - \Delta(\text{Corrupted})}{\Delta(\text{Full Model}) - \Delta(\text{Corrupted})}
$$

Each $\Delta$ is the mean logit difference between the correct and incorrect answer tokens over a split. An empty circuit scores 0, and a circuit that matches the full model scores 1. Edges outside the circuit take their activations from the paired corrupted prompt.

Seed 42 sets the configuration split and the main prompt pairs, seed 142 sets the paraphrase set, and seed 242 sets the numerical out-of-distribution set.
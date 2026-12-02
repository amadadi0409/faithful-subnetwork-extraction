"""
Shared helpers that every analysis script imports so they all use the same code.
It loads the models, reads the dataset splits, extracts circuits with the greedy search, and computes the logit difference metric.
The metric reads each example's last real token because eap.utils.tokenize_plus pads on the right.
Edge names keep q/k/v separate, and circuits are pruned the same way evaluate_graph prunes them.
It also computes normalized recovery against the corrupted baseline, circuit accuracy, and bootstrap intervals.
"""

import os
import heapq
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformer_lens import HookedTransformer

import config


# Model loading
def load_model(model_name, device=None):
    """Loads a HookedTransformer with the settings EAP-IG needs."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = HookedTransformer.from_pretrained_no_processing(
        model_name, device=device, dtype=dtype,
        fold_ln=False, center_writing_weights=False, center_unembed=False,
        trust_remote_code=True,
    )
    if model.tokenizer.pad_token is None:
        model.tokenizer.pad_token = model.tokenizer.eos_token
        model.cfg.pad_token_id = model.tokenizer.pad_token_id
    model.tokenizer.padding_side = "left"  # only affects model(str) calls; tokenize_plus forces right
    model.cfg.use_split_qkv_input = True
    model.cfg.use_attn_result = True
    model.cfg.use_hook_mlp_in = True
    model.cfg.ungroup_grouped_query_attention = True
    return model


def model_slug(model_name):
    return model_name.split("/")[-1]


def tasks():
    return [t for t in config.TASKS if t != "all"]

# Data
SPLIT_FILES = {
    "discovery": "probability_discovery_{}.csv",
    "val": "probability_val_{}.csv",
    "test_id": "probability_test_id_{}.csv",
    "test_paraphrase": "probability_test_paraphrase_{}.csv",
    "test_num_ood": "probability_test_num_ood_{}.csv",
}


def split_path(slug, split):
    """Path to a split's CSV. Raises instead of silently falling back to another file."""
    path = SPLIT_FILES[split].format(slug)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run create_expanded_dataset.py first.")
    return path


def collate_EAP(xs):
    clean, corrupted, labels = zip(*xs)
    return list(clean), list(corrupted), torch.tensor(labels, dtype=torch.long)


class EAPDataset(Dataset):
    def __init__(self, source, task_filter="all"):
        """source: a CSV path or a list of dicts with clean/corrupted/correct_idx/incorrect_idx."""
        self.df = pd.read_csv(source) if isinstance(source, str) else pd.DataFrame(source)
        if task_filter != "all":
            self.df = self.df[self.df["task"] == task_filter].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        return row["clean"], row["corrupted"], [int(row["correct_idx"]), int(row["incorrect_idx"])]

    def to_dataloader(self, batch_size=8):
        return DataLoader(self, batch_size=batch_size, collate_fn=collate_EAP, shuffle=False)

# Metrics (padding-safe; for use with eap.evaluate / eap.attribute only)
# eap.utils.tokenize_plus pads on the RIGHT, so we read position input_lengths - 1
# (the library passes input_lengths as the metric's third argument).
# Don't use these in scripts that tokenize with LEFT padding themselves
# (calculate_accuracy.py, causal_validation_mlps.py): position -1 is correct there.
def _final_logits(logits, input_lengths):
    idx = torch.arange(logits.size(0), device=logits.device)
    return logits[idx, input_lengths.to(logits.device) - 1]

def logit_diff(logits, clean_logits, input_lengths, labels, mean=True, loss=False):
    """logit(correct) - logit(incorrect) at each example's last real token.
    mean=False returns one value per example (use this for evaluation)."""
    final = _final_logits(logits, input_lengths)
    good_bad = torch.gather(final, -1, labels.to(final.device))
    diff = good_bad[:, 0] - good_bad[:, 1]
    if loss:
        diff = -diff
    if mean:
        diff = diff.mean()
    return diff


def per_example_logit_diff(logits, clean_logits, input_lengths, labels):
    return logit_diff(logits, clean_logits, input_lengths, labels, mean=False).float()


def per_example_correct(logits, clean_logits, input_lengths, labels):
    """1.0 where logit(correct) > logit(incorrect), else 0.0."""
    return (logit_diff(logits, clean_logits, input_lengths, labels, mean=False) > 0).float()


# Circuit extraction
def apply_greedy(graph, n, prune=True):
    """Selects up to n edges by backward greedy search from the logits (same algorithm
    the scripts used before), then prunes dangling nodes/edges exactly as
    eap.evaluate.evaluate_graph does. Returns the number of edges actually in the
    circuit after pruning, which is the size that gets evaluated and should be reported."""
    for edge in graph.edges.values():
        edge.in_graph = False

    nodes_with_outgoing = set(e.parent.name for e in graph.edges.values())
    all_nodes = nodes_with_outgoing.union(set(e.child.name for e in graph.edges.values()))
    sink_nodes = all_nodes - nodes_with_outgoing

    C_V = set(sink_nodes)
    C_E = set()
    child_to_edges = {}
    for edge in graph.edges.values():
        child_to_edges.setdefault(edge.child.name, []).append(edge)

    def score_of(e):
        return float(e.score.item()) if hasattr(e.score, "item") else float(e.score)

    candidate_edges = []
    for sink in C_V:
        for e in child_to_edges.get(sink, []):
            heapq.heappush(candidate_edges, (-abs(score_of(e)), id(e), e))

    added_edges = 0
    while added_edges < n and candidate_edges:
        _, _, e = heapq.heappop(candidate_edges)
        if e in C_E:
            continue
        C_E.add(e)
        e.in_graph = True
        added_edges += 1
        parent_name = e.parent.name
        if parent_name not in C_V:
            C_V.add(parent_name)
            for new_e in child_to_edges.get(parent_name, []):
                if new_e not in C_E:
                    heapq.heappush(candidate_edges, (-abs(score_of(new_e)), id(new_e), new_e))

    if prune:
        graph.prune()
    return int(graph.count_included_edges())


def circuit_edge_names(graph):
    """Names of edges in the circuit, keeping q/k/v separate (e.g. 'm3->a5.h2<q>')."""
    return {e.name for e in graph.edges.values() if e.in_graph}


def total_real_edges(graph):
    return int(graph.real_edge_mask.sum().item())


# Normalized recovery, accuracy and bootstrap
def recovery(circ, full, corr):
    """Normalized recovery = (circuit - corrupted) / (full - corrupted), from means.
    0 = circuit does no better than the corrupted run (empty circuit); 1 = full model."""
    denom = float(np.mean(full) - np.mean(corr))
    if abs(denom) < 1e-8:
        return float("nan")
    return float((np.mean(circ) - np.mean(corr)) / denom)


def bootstrap_recovery(circ, full, corr, n_boot=1000, seed=0, ci=95):
    """Bootstrap CI over examples. circ/full/corr are per-example arrays for the SAME
    examples in the same order; each resample keeps examples' three values together."""
    circ, full, corr = map(np.asarray, (circ, full, corr))
    rng = np.random.default_rng(seed)
    n = len(circ)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        stats.append(recovery(circ[idx], full[idx], corr[idx]))
    stats = np.array(stats)
    stats = stats[~np.isnan(stats)]
    lo, hi = np.percentile(stats, [(100 - ci) / 2, 100 - (100 - ci) / 2]) if len(stats) else (np.nan, np.nan)
    return float(lo), float(hi)


def bootstrap_mean(values, n_boot=1000, seed=0, ci=95):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(values)
    means = [values[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(means, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(lo), float(hi)
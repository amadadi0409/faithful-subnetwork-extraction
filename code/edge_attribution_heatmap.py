"""
Sums the absolute EAP-IG edge scores per layer and component type (Attention, MLP) for every model and task.
It shows two views side by side: grouped by SOURCE (edges out of a component) and by DESTINATION (edges into it).
The source view is the one to compare with causal_validation_mlps.py, because activation patching replaces a component's output.
Sums are not size-normalized, so attention layers (all heads x q/k/v) have many more edges than an MLP; the CSV also has edge counts and per-edge means.
Saves edge_attribution_heatmap_{model}_{task}.png and edge_attribution_by_layer_{model}_{task}.csv.
"""

import os
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from eap.graph import Graph, AttentionNode, MLPNode
from config import MODELS, TASKS

TYPES = ["Attention", "MLP"]


def layer_tables(graph):
    """Per (layer, type): summed |score|, edge count and mean |score|, grouped by source and by destination.
    Uses the score matrix directly; every real edge (including each q/k/v input) counts once."""
    scores = graph.scores.abs().float() * graph.real_edge_mask
    real = graph.real_edge_mask
    n_layers = graph.cfg["n_layers"]

    src_rows = {(t, l): [] for t in TYPES for l in range(n_layers)}
    dst_cols = {(t, l): [] for t in TYPES for l in range(n_layers)}
    for node in graph.nodes.values():
        if isinstance(node, AttentionNode):
            key = ("Attention", node.layer)
            dst_cols[key] += [graph.backward_index(node, qkv=q, attn_slice=False) for q in "qkv"]
        elif isinstance(node, MLPNode):
            key = ("MLP", node.layer)
            dst_cols[key].append(graph.backward_index(node, attn_slice=False))
        else:
            continue
        src_rows[key].append(graph.forward_index(node, attn_slice=False))

    rows = []
    for (t, l) in src_rows:
        r, c = src_rows[(t, l)], dst_cols[(t, l)]
        out_sum, out_n = float(scores[r].sum()), int(real[r].sum())
        in_sum, in_n = float(scores[:, c].sum()), int(real[:, c].sum())
        rows.append({"type": t, "layer": l,
                     "by_source_sum": out_sum, "by_source_edges": out_n, "by_source_mean": out_sum / out_n if out_n else 0.0,
                     "by_dest_sum": in_sum, "by_dest_edges": in_n, "by_dest_mean": in_sum / in_n if in_n else 0.0})
    return pd.DataFrame(rows)


def save_heatmap(table, model_name, task, filename):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5))
    for ax, col, title in [(axes[0], "by_source_sum", "Grouped by SOURCE (edges out of the component; compare with activation patching)"),
                           (axes[1], "by_dest_sum", "Grouped by DESTINATION (edges into the component)")]:
        pivot = table.pivot(index="type", columns="layer", values=col).reindex(TYPES)
        im = ax.imshow(pivot.values, aspect="auto")
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, fontsize=7)
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel("Layer")
        ax.set_title(title, fontsize=9)
        plt.colorbar(im, ax=ax).set_label("Sum of |EAP-IG edge score|", fontsize=8)
    fig.suptitle(f"Edge Attribution by Layer\n{model_name} | Task: {task.upper()}", fontsize=11)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close("all")
    print(f"  [✓] Saved {filename}")


def main():
    tasks = [t for t in TASKS if t != "all"]
    for model_name in MODELS:
        slug = model_name.split("/")[-1]
        print(f"\n{'='*70}\nEdge Attribution Heatmaps: {model_name}\n{'='*70}")
        for task in tasks:
            graph_path = f"probability_graph_full_{slug}_{task}.pt"
            if not os.path.exists(graph_path):
                raise FileNotFoundError(f"{graph_path} not found. Run run_eap_ig.py first.")
            graph = Graph.from_pt(graph_path)
            table = layer_tables(graph)
            table.insert(0, "task", task)
            table.insert(0, "model", slug)
            table.to_csv(f"edge_attribution_by_layer_{slug}_{task}.csv", index=False)
            save_heatmap(table, model_name, task, f"edge_attribution_heatmap_{slug}_{task}.png")
            del graph
            gc.collect()


if __name__ == "__main__":
    main()
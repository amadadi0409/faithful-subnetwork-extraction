"""
Finds the edges shared by ALL task circuits, at k* (from optimal_thresholds_{model}.json) and at a fixed budget of 1000 edges, and breaks them down by component type (Input, Attn, MLP, Logits).
Circuits are pruned exactly as they are when evaluated, and every q/k/v input counts as its own edge, so attention edges are no longer undercounted.
For context it also saves the same breakdown for every task circuit and for all edges in the model, so a share like "MLP -> MLP" can be compared to its base rate.
CPU only, it just reads the saved .pt graphs.
Saves shared_edges_all_tasks_{model}.csv, intersection_components_{model}_{setting}.csv, component_breakdown_{model}.csv and the heatmaps.
"""

import os
import gc
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from eap.graph import Graph
import config
import circuit_utils as cu

FIXED_N = 1000
CATEGORIES = ["Input", "Attn", "MLP", "Logits"]


def categorize_node(node_name):
    """Maps a node name ('input', 'a3.h2', 'a4.h0<q>', 'm5', 'logits') to its component type."""
    name = node_name.split("<")[0]
    if name == "input":
        return "Input"
    if name == "logits":
        return "Logits"
    if name.startswith("m") and name[1:].isdigit():
        return "MLP"
    if name.startswith("a") and "." in name:
        return "Attn"
    return "Other"


def component_counts(edge_names):
    """4x4 counts and percentages of source -> destination component types."""
    counts = pd.DataFrame(0, index=CATEGORIES, columns=CATEGORIES)
    for edge in edge_names:
        src, dst = edge.split("->")
        s, d = categorize_node(src), categorize_node(dst)
        if s in CATEGORIES and d in CATEGORIES:
            counts.loc[s, d] += 1
    total = int(counts.values.sum())
    pct = counts / total * 100.0 if total > 0 else counts.astype(float)
    return counts, pct, total


def breakdown_rows(model_slug, setting, label, edge_names):
    counts, pct, total = component_counts(edge_names)
    return [{"Model": model_slug, "Setting": setting, "Edge_Set": label, "Source": s, "Destination": d,
             "Count": int(counts.loc[s, d]), "Percent": float(pct.loc[s, d]), "Total_Edges": total}
            for s in CATEGORIES for d in CATEGORIES]


def plot_component_heatmap(pct_matrix, total_count, model_slug, title_suffix, filename):
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(pct_matrix, annot=True, fmt=".1f", cmap="Blues",
                cbar_kws={"label": "Percentage of Shared Edges (%)"}, linewidths=0.5, linecolor="white")
    plt.title(f"Component Connections in Shared Subgraph ({title_suffix})\n{model_slug} (Total Shared: {int(total_count)})", fontsize=11)
    plt.xlabel("Child / Destination Component", fontsize=10)
    plt.ylabel("Parent / Source Component", fontsize=10)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"  [✓] Saved {filename}")


def main():
    tasks = cu.tasks()

    for model_name in config.MODELS:
        slug = cu.model_slug(model_name)
        print(f"\n{'='*70}\nIntersection Circuit Analysis: {slug}\n{'='*70}")

        json_path = f"optimal_thresholds_{slug}.json"
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"{json_path} not found. Run cross_task_faithfulness.py first.")
        with open(json_path) as f:
            thresholds = json.load(f)

        settings = {"85faith": {}, f"fixed_{FIXED_N}": {}}
        all_edges = None
        breakdown = []

        # 1. Pruned circuits for every task (k* and fixed budget)
        for task in tasks:
            if task not in thresholds:
                raise KeyError(f"Task '{task}' missing from {json_path}")
            graph_path = f"probability_graph_full_{slug}_{task}.pt"
            if not os.path.exists(graph_path):
                raise FileNotFoundError(f"{graph_path} not found. Run run_eap_ig.py first.")
            g = Graph.from_pt(graph_path)
            if all_edges is None:
                all_edges = [e.name for e in g.edges.values()]
            for setting, budget in [("85faith", int(thresholds[task])), (f"fixed_{FIXED_N}", FIXED_N)]:
                kept = cu.apply_greedy(g, budget)
                settings[setting][task] = cu.circuit_edge_names(g)
                breakdown += breakdown_rows(slug, setting, task, settings[setting][task])
                print(f"  {task:<12} {setting:<11}: requested {budget:,}, kept {kept:,} edges")
            del g
            gc.collect()

        breakdown += breakdown_rows(slug, "all", "all_model_edges", all_edges)

        # 2. Edges shared by all tasks
        shared = {s: set.intersection(*[settings[s][t] for t in tasks]) for s in settings}
        for s, edges in shared.items():
            print(f"  Edges shared by ALL tasks ({s}): {len(edges):,}")
            breakdown += breakdown_rows(slug, s, "shared_all_tasks", edges)

        longest = max(len(e) for e in shared.values())
        cols = {f"Shared_Edges_{s}": sorted(e) + [""] * (longest - len(e)) for s, e in shared.items()}
        pd.DataFrame(cols).to_csv(f"shared_edges_all_tasks_{slug}.csv", index=False)
        pd.DataFrame(breakdown).to_csv(f"component_breakdown_{slug}.csv", index=False)
        print(f"  [✓] Saved shared_edges_all_tasks_{slug}.csv and component_breakdown_{slug}.csv")

        # 3. Heatmaps of the shared subgraph
        _, base_pct, _ = component_counts(all_edges)
        print("  Base rate across ALL model edges (%):")
        print(base_pct.round(1).to_string())
        for s, title in [("85faith", "k* circuits"), (f"fixed_{FIXED_N}", f"Fixed N={FIXED_N}")]:
            if len(shared[s]) == 0:
                print(f"  [!] No edges shared by all tasks ({s}); skipping heatmap.")
                continue
            _, pct, total = component_counts(shared[s])
            pct.to_csv(f"intersection_components_{slug}_{s}.csv")
            plot_component_heatmap(pct, total, slug, title, f"intersection_circuit_components_{slug}_{s}.png")

    print("\n" + "=" * 70)
    print("ALL INTERSECTION CIRCUIT ANALYSES COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
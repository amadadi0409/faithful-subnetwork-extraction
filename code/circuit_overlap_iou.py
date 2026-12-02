"""
Measures how much the task circuits overlap, both at k* (from optimal_thresholds_{model}.json) and at a fixed budget of 1000 edges.
Circuits are pruned exactly as they are when evaluated, and every q/k/v input counts as its own edge so the counts match the real edge counts.
For each pair of tasks it reports edge IoU, node IoU, and directional recall |A ∩ B| / |B|.
Each overlap is compared to a layer/type-matched null (random edge sets with the same number of edges per source layer/type and destination) and gets an empirical p-value.
CPU only, it just reads the saved .pt graphs.
"""

import os
import gc
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist
from eap.graph import Graph
import config
import circuit_utils as cu

FIXED_N = 1000
N_NULL = 1000         # random edge sets per task and setting for the matched null
NULL_CHUNK = 20       # null draws generated at a time (keeps memory small on large models)
SEED = 42

# Grouped categories for visual separation
FORMAL_TASKS_SET = {"comparison", "logic"}
FUNCTIONAL_TASKS_SET = {"complement", "summation"}


def ordered_tasks():
    raw = cu.tasks()
    formal = [t for t in raw if t in FORMAL_TASKS_SET]
    functional = [t for t in raw if t in FUNCTIONAL_TASKS_SET]
    other = [t for t in raw if t not in FORMAL_TASKS_SET and t not in FUNCTIONAL_TASKS_SET]
    return formal + functional + other, len(formal)


# Circuits as boolean masks over the (source node, destination input) edge matrix.
# One matrix cell = one real edge, with q/k/v inputs as separate columns.
def source_groups(graph):
    """Group id for every source row: input, then per layer the attention heads and the MLP.
    The null keeps the circuit's edge count in every (source group, destination column) cell."""
    groups = torch.zeros(graph.n_forward, dtype=torch.long)
    for node in graph.nodes.values():
        if node.name in ("input", "logits"):
            continue
        idx = graph.forward_index(node, attn_slice=False)
        groups[idx] = 1 + 2 * node.layer + (0 if node.name.startswith("a") else 1)
    return groups


def matched_null_masks(circuit, real, groups, n_samples, seed):
    """n_samples random edge masks with exactly the circuit's edge count in every
    (source group, destination column) cell. Not connectivity-matched: random edges are
    not pruned, which only matters for which edges are drawn, not how many."""
    gen = torch.Generator().manual_seed(seed)
    out = torch.zeros((n_samples,) + circuit.shape, dtype=torch.bool)
    for gid in groups.unique().tolist():
        rows = torch.nonzero(groups == gid).flatten()
        c_sub, r_sub = circuit[rows], real[rows]            # (rows, cols)
        need = c_sub.sum(0)                                   # circuit edges per destination column
        if int(need.sum()) == 0:
            continue
        scores = torch.rand((n_samples,) + r_sub.shape, generator=gen)
        scores[:, ~r_sub] = -1.0                              # only real edges can be drawn
        rank = scores.argsort(dim=1, descending=True).argsort(dim=1)
        out[:, rows] = (rank < need.unsqueeze(0).unsqueeze(0)) & r_sub.unsqueeze(0)
    return out


def iou(a, b):
    u = int((a | b).sum())
    return int((a & b).sum()) / u if u else 0.0


def recall(a, b):
    """Directional recall: fraction of B's edges that are also in A."""
    nb = int(b.sum())
    return int((a & b).sum()) / nb if nb else 0.0


def set_iou(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def overlap_matrices(masks, node_sets, tasks):
    n = len(tasks)
    e_iou, n_iou, e_rec = (np.full((n, n), np.nan) for _ in range(3))
    for i, a in enumerate(tasks):
        for j, b in enumerate(tasks):
            e_iou[i, j] = iou(masks[a], masks[b])
            e_rec[i, j] = recall(masks[a], masks[b])
            n_iou[i, j] = set_iou(node_sets[a], node_sets[b])
    return e_iou, n_iou, e_rec


def null_comparison(masks, real, groups, tasks, setting, total_edges, seed_base):
    """Observed overlap vs. the matched null. Null draws are generated in chunks so memory
    stays small: draw i of task A is paired with draw i of task B.
    p = (1 + #null >= observed) / (1 + N_NULL). Also reports the uniform-random
    expectation the previous version used, for comparison only."""
    pairs = [(a, b) for a in tasks for b in tasks if a != b]
    null_iou = {p: [] for p in pairs}
    null_rec = {p: [] for p in pairs}
    done = 0
    while done < N_NULL:
        n = min(NULL_CHUNK, N_NULL - done)
        draws = {t: matched_null_masks(masks[t], real, groups, n, seed=seed_base + 7919 * done + 31 * i)
                 for i, t in enumerate(tasks)}
        for a, b in pairs:
            inter = (draws[a] & draws[b]).flatten(1).sum(1).double()
            union = (draws[a] | draws[b]).flatten(1).sum(1).double()
            null_iou[(a, b)] += (inter / union.clamp(min=1)).tolist()
            null_rec[(a, b)] += (inter / max(int(masks[b].sum()), 1)).tolist()
        del draws
        done += n

    rows = []
    for a, b in pairs:
        A, B = masks[a], masks[b]
        ni, nr = np.array(null_iou[(a, b)]), np.array(null_rec[(a, b)])
        obs_iou, obs_rec = iou(A, B), recall(A, B)
        sa, sb = int(A.sum()), int(B.sum())
        exp_inter = sa * sb / total_edges
        rows.append({
            "setting": setting, "task_a": a, "task_b": b, "size_a": sa, "size_b": sb,
            "intersection": int((A & B).sum()),
            "iou": obs_iou, "null_iou_mean": float(ni.mean()), "null_iou_95th": float(np.percentile(ni, 95)),
            "iou_p_value": (1 + int((ni >= obs_iou).sum())) / (1 + len(ni)),
            "recall_a_captures_b": obs_rec, "null_recall_mean": float(nr.mean()),
            "null_recall_95th": float(np.percentile(nr, 95)),
            "recall_p_value": (1 + int((nr >= obs_rec).sum())) / (1 + len(nr)),
            "uniform_random_expected_iou": exp_inter / (sa + sb - exp_inter) if (sa + sb - exp_inter) > 0 else 0.0,
            "n_null": len(ni),
        })
    return rows


# Plots
def plot_heatmap(matrix, tasks, num_formal, title, cbar_label, xlabel, ylabel, cmap, filename):
    n = len(tasks)
    plt.figure(figsize=(8, 6))
    plt.imshow(np.nan_to_num(matrix), cmap=cmap, aspect="auto", vmin=0, vmax=1)
    plt.xticks(np.arange(n), tasks, rotation=45, ha="right", fontsize=10)
    plt.yticks(np.arange(n), tasks, fontsize=10)
    plt.xlabel(xlabel, fontsize=11)
    plt.ylabel(ylabel, fontsize=11)
    plt.title(title, fontsize=12)
    if 0 < num_formal < n:
        plt.axhline(y=num_formal - 0.5, color="black", linewidth=2)
        plt.axvline(x=num_formal - 0.5, color="black", linewidth=2)
    for r in range(n):
        for c in range(n):
            val = matrix[r, c]
            plt.text(c, r, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.5 else "black")
    plt.colorbar(label=cbar_label)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def plot_node_edge_side_by_side(node_m, edge_m, tasks, num_formal, slug, filename):
    n = len(tasks)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), gridspec_kw={"wspace": 0.1})
    axes[0].imshow(np.nan_to_num(node_m), cmap="Blues", vmin=0, vmax=1)
    axes[0].set_title("Node-Level IoU", fontsize=12, pad=12)
    im1 = axes[1].imshow(np.nan_to_num(edge_m), cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title("Edge-Level IoU", fontsize=12, pad=12)
    for k, ax in enumerate(axes):
        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(tasks, rotation=45, ha="right", fontsize=10)
        ax.set_yticklabels(tasks if k == 0 else [], fontsize=10)
        ax.set_xticks(np.arange(-.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-.5, n, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=2.0)
        if 0 < num_formal < n:
            ax.axhline(y=num_formal - 0.5, color="black", linewidth=1.5)
            ax.axvline(x=num_formal - 0.5, color="black", linewidth=1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im1, cax=cbar_ax).outline.set_visible(False)
    plt.suptitle(f"Structural Circuit Overlap ({slug} - k* circuits)", fontsize=13, y=0.98)
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()


def plot_dendrogram(matrix, tasks, title, filename):
    try:
        plt.figure(figsize=(8, 6))
        linkage = hierarchy.linkage(pdist(np.nan_to_num(matrix), metric="euclidean"), method="average")
        hierarchy.dendrogram(linkage, labels=tasks, leaf_rotation=45)
        plt.title(title, fontsize=12)
        plt.ylabel("Euclidean Distance", fontsize=10)
        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        plt.close()
    except Exception as e:
        print(f"  [!] Dendrogram skipped for {filename}: {e}")


# Main
def main():
    tasks, num_formal = ordered_tasks()

    for model_name in config.MODELS:
        slug = cu.model_slug(model_name)
        print(f"\n{'=' * 70}\nCircuit Overlap & Recall Analysis: {slug}\n{'=' * 70}")

        json_path = f"optimal_thresholds_{slug}.json"
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"{json_path} not found. Run cross_task_faithfulness.py first.")
        with open(json_path) as f:
            thresholds = json.load(f)

        settings = ["kstar", f"fixed_{FIXED_N}"]
        masks = {s: {} for s in settings}
        node_sets = {s: {} for s in settings}
        size_rows = []
        total_edges, real, groups = None, None, None

        # 1. Pruned circuits (k* and fixed budget) and their matched nulls
        print("\n[1/3] Extracting circuits...")
        for task in tasks:
            if task not in thresholds:
                raise KeyError(f"Task '{task}' missing from {json_path}")
            graph_path = f"probability_graph_full_{slug}_{task}.pt"
            if not os.path.exists(graph_path):
                raise FileNotFoundError(f"{graph_path} not found. Run run_eap_ig.py first.")
            g = Graph.from_pt(graph_path)
            total_edges = cu.total_real_edges(g)
            real, groups = g.real_edge_mask.clone(), source_groups(g)

            for setting, budget in [("kstar", int(thresholds[task])), (f"fixed_{FIXED_N}", FIXED_N)]:
                kept = cu.apply_greedy(g, budget)
                mask = g.in_graph.clone() & g.real_edge_mask
                masks[setting][task] = mask
                node_sets[setting][task] = {n.name for n in g.nodes.values() if n.in_graph}
                size_rows.append({
                    "Model": slug, "Task": task, "Setting": setting, "Edges_Requested": budget,
                    "Edges_After_Prune": kept, "Nodes_After_Prune": len(node_sets[setting][task]),
                    "Total_Real_Edges": total_edges, "Percentage_of_Model": 100.0 * kept / total_edges,
                })
                print(f"  {task:<12} {setting:<11}: requested {budget:,}, kept {kept:,} edges "
                      f"({100.0 * kept / total_edges:.2f}%), {len(node_sets[setting][task])} nodes")
            del g
            gc.collect()

        pd.DataFrame(size_rows).to_csv(f"circuit_sizes_{slug}.csv", index=False)
        print(f"  [✓] Saved circuit_sizes_{slug}.csv")

        # 2. Overlap matrices and matched-null comparisons
        print(f"\n[2/3] Computing overlap matrices and matched null ({N_NULL} draws per task)...")
        null_rows, mats = [], {}
        for s_idx, setting in enumerate(settings):
            mats[setting] = overlap_matrices(masks[setting], node_sets[setting], tasks)
            null_rows += null_comparison(masks[setting], real, groups, tasks, setting, total_edges,
                                         seed_base=SEED + 1_000_003 * s_idx)

        e_iou, n_iou, e_rec = mats["kstar"]
        f_iou, f_niou, f_rec = mats[f"fixed_{FIXED_N}"]
        pd.DataFrame(e_iou, index=tasks, columns=tasks).to_csv(f"circuit_overlap_edge_iou_{slug}_85faith.csv")
        pd.DataFrame(e_rec, index=tasks, columns=tasks).to_csv(f"circuit_overlap_edge_recall_{slug}_85faith.csv")
        pd.DataFrame(n_iou, index=tasks, columns=tasks).to_csv(f"circuit_overlap_node_iou_{slug}_85faith.csv")
        pd.DataFrame(f_iou, index=tasks, columns=tasks).to_csv(f"circuit_overlap_fixed_{FIXED_N}_{slug}.csv")
        pd.DataFrame(f_rec, index=tasks, columns=tasks).to_csv(f"circuit_overlap_edge_recall_fixed_{FIXED_N}_{slug}.csv")
        pd.DataFrame(null_rows).to_csv(f"overlap_matched_null_{slug}.csv", index=False)
        print(f"  [✓] Saved overlap matrices and overlap_matched_null_{slug}.csv")
        for r in null_rows:
            print(f"  [{r['setting']:<10}] {r['task_a']:<11} vs {r['task_b']:<11}: "
                  f"IoU={r['iou']:.3f} (null mean {r['null_iou_mean']:.3f}, p={r['iou_p_value']:.4f}) | "
                  f"recall={r['recall_a_captures_b']:.3f} (null mean {r['null_recall_mean']:.3f}, p={r['recall_p_value']:.4f})")

        # 3. Plots
        print("\n[3/3] Plotting...")
        plot_heatmap(e_iou, tasks, num_formal, f"Circuit Edge Overlap (IoU) - k* circuits\n{slug}",
                     "Intersection over Union (IoU)", "Task B", "Task A", "Purples",
                     f"circuit_overlap_edge_iou_{slug}_85faith.png")
        plot_heatmap(e_rec, tasks, num_formal, f"Directional Edge Recall (|A ∩ B| / |B|) - k* circuits\n{slug}",
                     "Recall (|A ∩ B| / |B|)", "Reference Task B", "Capturing Task A", "Blues",
                     f"circuit_overlap_edge_recall_{slug}_85faith.png")
        plot_heatmap(f_iou, tasks, num_formal, f"Circuit Edge Overlap (IoU) - Fixed {FIXED_N} Edges\n{slug}",
                     "Intersection over Union (IoU)", "Task B", "Task A", "Purples",
                     f"circuit_overlap_edge_iou_{slug}_fixed_{FIXED_N}.png")
        plot_node_edge_side_by_side(n_iou, e_iou, tasks, num_formal, slug, f"figure5_style_overlap_{slug}_85faith.png")
        plot_dendrogram(e_iou, tasks, f"Hierarchical Clustering for Edge IoU\n{slug}", f"dendrogram_iou_{slug}.png")
        plot_dendrogram(e_rec, tasks, f"Hierarchical Clustering for Edge Recall\n{slug}", f"dendrogram_recall_{slug}.png")
        print("  [✓] Saved heatmaps and dendrograms")

        del masks
        gc.collect()

    print("\n" + "=" * 70)
    print("ALL CIRCUIT OVERLAP ANALYSES COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
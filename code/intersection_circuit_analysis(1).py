"""
Script: intersection_circuit_analysis.py
Extracts circuits using pre-computed JSON thresholds and computes the 
global intersection (edges that appear across ALL tasks).
Calculates and plots the distribution of component connections (e.g., Attn -> MLP, MLP -> Attn).

Outputs per model:
- intersection_circuit_components_{model}_85faith.png
- intersection_circuit_components_{model}_fixed_1000.png
- shared_edges_all_tasks_{model}.csv
- intersection_components_{model}.csv
"""

import os
import gc
import json
import heapq
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from eap.graph import Graph
import config

FIXED_N = 1000
CATEGORIES = ["Input", "Attn", "MLP", "Logits"]

def apply_greedy(graph, n):
    """Extracts top n connected edges using backward topological search."""
    for edge in graph.edges.values():
        edge.in_graph = False
        
    nodes_with_outgoing = set(e.parent.name for e in graph.edges.values())
    all_nodes = set(e.parent.name for e in graph.edges.values()).union(set(e.child.name for e in graph.edges.values()))
    sink_nodes = all_nodes - nodes_with_outgoing
    
    C_V = set(sink_nodes)
    C_E = set()
    child_to_edges = {}
    for edge in graph.edges.values():
        child_to_edges.setdefault(edge.child.name, []).append(edge)
        
    candidate_edges = []
    for sink in C_V:
        if sink in child_to_edges:
            for e in child_to_edges[sink]:
                score = float(e.score.item()) if hasattr(e.score, 'item') else float(e.score)
                heapq.heappush(candidate_edges, (-abs(score), id(e), e))
                
    added_edges = 0
    while added_edges < n and candidate_edges:
        neg_abs_score, _, e = heapq.heappop(candidate_edges)
        if e in C_E:
            continue
        C_E.add(e)
        e.in_graph = True
        added_edges += 1
        parent_name = e.parent.name
        if parent_name not in C_V:
            C_V.add(parent_name)
            if parent_name in child_to_edges:
                for new_e in child_to_edges[parent_name]:
                    if new_e not in C_E:
                        score = float(new_e.score.item()) if hasattr(new_e.score, 'item') else float(new_e.score)
                        heapq.heappush(candidate_edges, (-abs(score), id(new_e), new_e))

def categorize_node(node_name):
    """Maps graph node names to high-level architectural categories."""
    name = str(node_name).lower().strip()
    if any(k in name for k in ["embed", "input", "pos"]):
        return "Input"
    elif any(k in name for k in ["unembed", "logit"]):
        return "Logits"
    elif "mlp" in name or (name.startswith("m") and name[1:].isdigit()):
        return "MLP"
    elif "attn" in name or (name.startswith("a") and "." in name) or any(name.startswith(p) and "." in name for p in ["q", "k", "v"]):
        return "Attn"
    else:
        return "Other"

def compute_component_matrix(edge_set):
    """Computes a 4x4 matrix of source -> destination component connection percentages."""
    type_matrix = pd.DataFrame(0.0, index=CATEGORIES, columns=CATEGORIES)
    for edge in edge_set:
        if "->" not in edge:
            continue
        src_name, dst_name = edge.split("->")
        src_cat = categorize_node(src_name)
        dst_cat = categorize_node(dst_name)
        if src_cat in CATEGORIES and dst_cat in CATEGORIES:
            type_matrix.loc[src_cat, dst_cat] += 1.0

    total_count = type_matrix.values.sum()
    pct_matrix = (type_matrix / total_count * 100.0) if total_count > 0 else type_matrix
    return type_matrix, pct_matrix, total_count

def plot_component_heatmap(pct_matrix, total_count, model_slug, title_suffix, filename):
    """Generates and saves the component transition heatmap."""
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(
        pct_matrix,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        cbar_kws={'label': 'Percentage of Shared Edges (%)'},
        linewidths=0.5,
        linecolor='white'
    )
    plt.title(f"Component Connections in Shared Subgraph ({title_suffix})\n{model_slug} (Total Shared: {int(total_count)})", fontsize=11)
    plt.xlabel("Child / Destination Component", fontsize=10)
    plt.ylabel("Parent / Source Component", fontsize=10)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"  [✓] Saved {filename}")

def main():
    tasks = [t for t in config.TASKS if t != "all"]

    for model_name in config.MODELS:
        model_slug = model_name.split("/")[-1]
        print(f"\n{'='*70}\nIntersection Circuit Analysis: {model_slug}\n{'='*70}")
        
        json_path = f"optimal_thresholds_{model_slug}.json"
        if not os.path.exists(json_path):
            print(f"[!] Missing {json_path}. Run cross_task_faithfulness.py first.")
            continue

        with open(json_path, "r") as f:
            optimal_thresholds = json.load(f)

        task_edges_85 = []
        task_edges_fixed = []

        # ---------------------------------------------------------------------
        # 1. Extract Edges for All Tasks (85% Faithfulness & Fixed N=1000)
        # ---------------------------------------------------------------------
        for task in tasks:
            input_pt = f"probability_graph_full_{model_slug}_{task}.pt"
            if not os.path.exists(input_pt) or task not in optimal_thresholds:
                continue
            
            # A. 85% Faithfulness Circuit
            g_85 = Graph.from_pt(input_pt)
            opt_n = optimal_thresholds[task]
            apply_greedy(g_85, opt_n)
            edges_85 = set(f"{e.parent.name}->{e.child.name}" for e in g_85.edges.values() if e.in_graph)
            task_edges_85.append(edges_85)
            del g_85

            # B. Fixed N=1000 Circuit
            g_fixed = Graph.from_pt(input_pt)
            apply_greedy(g_fixed, FIXED_N)
            edges_fixed = set(f"{e.parent.name}->{e.child.name}" for e in g_fixed.edges.values() if e.in_graph)
            task_edges_fixed.append(edges_fixed)
            del g_fixed

            gc.collect()

        if not task_edges_85:
            print("[!] No circuits loaded. Skipping.")
            continue

        # ---------------------------------------------------------------------
        # 2. Compute Global Intersections
        # ---------------------------------------------------------------------
        global_intersection_85 = set.intersection(*task_edges_85)
        global_intersection_fixed = set.intersection(*task_edges_fixed)

        print(f"  Total Shared Edges across ALL tasks (85% Faithfulness): {len(global_intersection_85)}")
        print(f"  Total Shared Edges across ALL tasks (Fixed N={FIXED_N}):  {len(global_intersection_fixed)}")

        # Save list of shared edges to CSV
        shared_df = pd.DataFrame({
            "Shared_Edges_85Faith": list(global_intersection_85) + [""] * (max(len(global_intersection_85), len(global_intersection_fixed)) - len(global_intersection_85)),
            "Shared_Edges_Fixed1000": list(global_intersection_fixed) + [""] * (max(len(global_intersection_85), len(global_intersection_fixed)) - len(global_intersection_fixed))
        })
        shared_df.to_csv(f"shared_edges_all_tasks_{model_slug}.csv", index=False)
        print(f"  [✓] Saved shared_edges_all_tasks_{model_slug}.csv")

        # ---------------------------------------------------------------------
        # 3. Plot Component Transitions for Both Conditions
        # ---------------------------------------------------------------------
        # Plot 85% Faithfulness Intersection
        if len(global_intersection_85) > 0:
            count_mat, pct_mat, total = compute_component_matrix(global_intersection_85)
            pct_mat.to_csv(f"intersection_components_{model_slug}_85faith.csv")
            plot_component_heatmap(
                pct_mat, total, model_slug, "85% Faithfulness",
                f"intersection_circuit_components_{model_slug}_85faith.png"
            )
        else:
            print("  [!] 85% Intersection is empty (expected if one circuit is extremely small).")

        # Plot Fixed N=1000 Intersection
        if len(global_intersection_fixed) > 0:
            count_mat_f, pct_mat_f, total_f = compute_component_matrix(global_intersection_fixed)
            pct_mat_f.to_csv(f"intersection_components_{model_slug}_fixed_1000.csv")
            plot_component_heatmap(
                pct_mat_f, total_f, model_slug, f"Fixed N={FIXED_N}",
                f"intersection_circuit_components_{model_slug}_fixed_1000.png"
            )

    print("\n" + "="*70)
    print("ALL INTERSECTION CIRCUIT ANALYSES COMPLETED")
    print("="*70)

if __name__ == "__main__":
    main()
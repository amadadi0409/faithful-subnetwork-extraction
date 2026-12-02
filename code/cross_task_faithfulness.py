"""
Finds each task's circuit on the validation split, then tests every circuit on every task's held-out test split.
k* is the smallest circuit whose normalized recovery, (circuit - corrupted) / (full - corrupted), reaches 85% on validation.
Every result is computed per example with the padding-safe metric from circuit_utils.py, and comes with circuit accuracy and a 95% bootstrap interval.
optimal_thresholds_{model}.json keeps the same format as before because overlap, intersection, lexical and edge-level scripts read it.
Also saves baselines, circuit sizes, cross-task recovery/accuracy/raw matrices, per-example values, and the heatmap and dendrogram.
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
from eap.evaluate import evaluate_graph, evaluate_baseline
import config
import circuit_utils as cu

BATCH_SIZE = 8
TARGET_RECOVERY = 0.85
SWEEP_FRACTIONS = [0.001, 0.005] + [i * 0.01 for i in range(1, 101)]

# Grouped categories for visual separation in heatmaps
FORMAL_TASKS_SET = {"comparison", "logic"}
FUNCTIONAL_TASKS_SET = {"complement", "summation"}

METRICS = [cu.per_example_logit_diff, cu.per_example_correct]


def ordered_tasks():
    raw = cu.tasks()
    formal = [t for t in raw if t in FORMAL_TASKS_SET]
    functional = [t for t in raw if t in FUNCTIONAL_TASKS_SET]
    other = [t for t in raw if t not in FORMAL_TASKS_SET and t not in FUNCTIONAL_TASKS_SET]
    return formal + functional + other, len(formal)


def baselines(model, loader):
    """Per-example full-model and corrupted-run logit diffs and accuracy (clean labels)."""
    full_ld, full_acc = evaluate_baseline(model, loader, METRICS, quiet=True)
    corr_ld, corr_acc = evaluate_baseline(model, loader, METRICS, run_corrupted=True, quiet=True)
    return {"full_ld": full_ld.numpy(), "full_acc": full_acc.numpy(),
            "corr_ld": corr_ld.numpy(), "corr_acc": corr_acc.numpy()}


def evaluate_circuit(model, graph, loader):
    """Per-example circuit logit diffs and accuracy. evaluate_graph prunes the graph first."""
    ld, acc = evaluate_graph(model, graph, loader, METRICS, quiet=True)
    return ld.numpy(), acc.numpy()


def find_k_star(model, graph, val_loader, val_base, task):
    """Smallest requested budget whose circuit reaches TARGET_RECOVERY on validation."""
    total = cu.total_real_edges(graph)
    print(f"    Searching for the smallest circuit with >= {TARGET_RECOVERY:.0%} recovery on validation...")
    for frac in SWEEP_FRACTIONS:
        k = min(total, max(1, int(total * frac)))
        kept = cu.apply_greedy(graph, k)
        ld, _ = evaluate_circuit(model, graph, val_loader)
        rec = cu.recovery(ld, val_base["full_ld"], val_base["corr_ld"])
        if rec >= TARGET_RECOVERY:
            print(f"    -> k*={k:,} requested ({frac:.1%}), {kept:,} edges after pruning, val recovery={rec:.1%} ({task})")
            return k, kept, rec, True
    kept = cu.apply_greedy(graph, total)
    ld, _ = evaluate_circuit(model, graph, val_loader)
    rec = cu.recovery(ld, val_base["full_ld"], val_base["corr_ld"])
    print(f"    -> WARNING: never reached {TARGET_RECOVERY:.0%} for '{task}'. Using all edges (val recovery={rec:.1%}).")
    return total, kept, rec, False


def plot_heatmap(matrix, tasks, num_formal, title, cbar_label, filename):
    n = len(tasks)
    plt.figure(figsize=(9, 7))
    im = plt.imshow(np.nan_to_num(matrix), cmap="Blues", aspect="auto", vmin=0.0, vmax=1.0)
    plt.xticks(np.arange(n), tasks, rotation=45, ha="right", fontsize=10)
    plt.yticks(np.arange(n), tasks, fontsize=10)
    plt.xlabel("Target Task (Evaluated Data)", fontsize=11)
    plt.ylabel("Source Task (Extracted Circuit)", fontsize=11)
    plt.title(title, fontsize=12)
    if 0 < num_formal < n:
        plt.axhline(y=num_formal - 0.5, color="black", linewidth=2)
        plt.axvline(x=num_formal - 0.5, color="black", linewidth=2)
    for r in range(n):
        for c in range(n):
            val = matrix[r, c]
            plt.text(c, r, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.6 else "black")
    cbar = plt.colorbar(im, fraction=0.046, pad=0.08)
    cbar.set_label(cbar_label, fontsize=10)
    plt.tight_layout(rect=[0, 0, 0.92, 0.94])
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"  [✓] Saved {filename}")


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
        print(f"  [✓] Saved {filename}")
    except Exception as e:
        print(f"  [!] Dendrogram skipped: {e}")


def main():
    from huggingface_hub import login
    token = os.environ.get("HF_TOKEN", getattr(config, "HF_TOKEN", None))
    if token:
        login(token=token)

    tasks, num_formal = ordered_tasks()
    n_tasks = len(tasks)

    for model_name in config.MODELS:
        slug = cu.model_slug(model_name)
        print(f"\n{'='*70}\nCross-Task Faithfulness Evaluation: {model_name}\n{'='*70}", flush=True)

        # No fallback to other files: validation and test must exist
        val_csv = cu.split_path(slug, "val")
        test_csv = cu.split_path(slug, "test_id")
        model = cu.load_model(model_name)

        # 1. Full-model and corrupted baselines on validation and test
        print("\n[1/3] Computing full-model and corrupted baselines...")
        val_info, test_info, baseline_rows = {}, {}, []
        for task in tasks:
            val_loader = cu.EAPDataset(val_csv, task_filter=task).to_dataloader(BATCH_SIZE)
            test_loader = cu.EAPDataset(test_csv, task_filter=task).to_dataloader(BATCH_SIZE)
            if len(val_loader.dataset) == 0 or len(test_loader.dataset) == 0:
                raise ValueError(f"No validation or test rows for task '{task}' ({slug})")
            with torch.no_grad():
                vb = baselines(model, val_loader)
                tb = baselines(model, test_loader)
            val_info[task] = {"loader": val_loader, **vb}
            test_info[task] = {"loader": test_loader, **tb}
            for split, b in [("val", vb), ("test_id", tb)]:
                baseline_rows.append({
                    "model": slug, "task": task, "split": split, "n_examples": len(b["full_ld"]),
                    "full_logit_diff_mean": float(np.mean(b["full_ld"])), "full_logit_diff_std": float(np.std(b["full_ld"])),
                    "corrupted_logit_diff_mean": float(np.mean(b["corr_ld"])), "corrupted_logit_diff_std": float(np.std(b["corr_ld"])),
                    "full_accuracy": float(np.mean(b["full_acc"])), "corrupted_accuracy": float(np.mean(b["corr_acc"])),
                })
            print(f"  Task '{task:<12}': test full LD={np.mean(tb['full_ld']):+.3f}  corrupted LD={np.mean(tb['corr_ld']):+.3f}  "
                  f"full acc={np.mean(tb['full_acc']):.1%}")
        pd.DataFrame(baseline_rows).to_csv(f"baseline_logits_{slug}.csv", index=False)
        print(f"  [✓] Saved baseline_logits_{slug}.csv")

        # 2. Find k* on validation and freeze each circuit
        print("\n[2/3] Selecting circuits on the validation split...")
        thresholds, size_rows, circuits = {}, [], {}
        for task in tasks:
            graph_path = f"probability_graph_full_{slug}_{task}.pt"
            if not os.path.exists(graph_path):
                raise FileNotFoundError(f"{graph_path} not found. Run run_eap_ig.py first.")
            g = Graph.from_pt(graph_path)
            with torch.no_grad():
                k, kept, val_rec, reached = find_k_star(model, g, val_info[task]["loader"], val_info[task], task)
            cu.apply_greedy(g, k)
            total = cu.total_real_edges(g)
            thresholds[task] = k
            circuits[task] = g
            size_rows.append({
                "model": slug, "task": task, "k_requested": k, "edges_after_prune": kept,
                "nodes_after_prune": int(g.count_included_nodes()), "total_real_edges": total,
                "pct_of_edges_after_prune": 100.0 * kept / total,
                "val_recovery": val_rec, "reached_target": reached,
            })
        with open(f"optimal_thresholds_{slug}.json", "w") as f:
            json.dump(thresholds, f, indent=2)
        pd.DataFrame(size_rows).to_csv(f"circuit_selection_{slug}.csv", index=False)
        print(f"  [✓] Saved optimal_thresholds_{slug}.json and circuit_selection_{slug}.csv")

        # 3. Cross-task evaluation on the held-out test split
        print("\n[3/3] Evaluating every circuit on every task's test split...")
        recovery_m = np.full((n_tasks, n_tasks), np.nan)
        accuracy_m = np.full((n_tasks, n_tasks), np.nan)
        raw_m = np.full((n_tasks, n_tasks), np.nan)
        result_rows, example_rows = [], []

        for i, source in enumerate(tasks):
            g = circuits[source]
            for j, target in enumerate(tasks):
                t = test_info[target]
                with torch.no_grad():
                    ld, acc = evaluate_circuit(model, g, t["loader"])
                rec = cu.recovery(ld, t["full_ld"], t["corr_ld"])
                lo, hi = cu.bootstrap_recovery(ld, t["full_ld"], t["corr_ld"])
                recovery_m[i, j], accuracy_m[i, j], raw_m[i, j] = rec, float(np.mean(acc)), float(np.mean(ld))
                result_rows.append({
                    "model": slug, "source_task": source, "target_task": target, "n_examples": len(ld),
                    "edges_after_prune": int(g.count_included_edges()),
                    "circuit_logit_diff_mean": float(np.mean(ld)), "circuit_logit_diff_std": float(np.std(ld)),
                    "full_logit_diff_mean": float(np.mean(t["full_ld"])), "corrupted_logit_diff_mean": float(np.mean(t["corr_ld"])),
                    "recovery": rec, "recovery_ci_low": lo, "recovery_ci_high": hi,
                    "circuit_accuracy": float(np.mean(acc)), "full_accuracy": float(np.mean(t["full_acc"])),
                    # old ratio kept only for comparison with the previous version of the paper
                    "old_ratio_circuit_over_full": float(np.mean(ld) / np.mean(t["full_ld"])) if np.mean(t["full_ld"]) != 0 else np.nan,
                })
                for e in range(len(ld)):
                    example_rows.append({"model": slug, "source_task": source, "target_task": target, "example": e,
                                         "full_logit_diff": float(t["full_ld"][e]), "corrupted_logit_diff": float(t["corr_ld"][e]),
                                         "circuit_logit_diff": float(ld[e]), "circuit_correct": float(acc[e])})
                print(f"  [Circuit: {source:<12}] -> [Test: {target:<12}]: recovery={rec:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
                      f"acc={np.mean(acc):.1%}  raw LD={np.mean(ld):+.3f}")

        pd.DataFrame(result_rows).to_csv(f"cross_task_results_{slug}.csv", index=False)
        pd.DataFrame(example_rows).to_csv(f"cross_task_per_example_{slug}.csv", index=False)
        pd.DataFrame(recovery_m, index=tasks, columns=tasks).to_csv(f"cross_task_faithfulness_{slug}.csv")
        pd.DataFrame(accuracy_m, index=tasks, columns=tasks).to_csv(f"cross_task_accuracy_{slug}.csv")
        pd.DataFrame(raw_m, index=tasks, columns=tasks).to_csv(f"raw_circuit_logits_{slug}.csv")
        print(f"  [✓] Saved cross_task_results_{slug}.csv, cross_task_per_example_{slug}.csv, "
              f"cross_task_faithfulness_{slug}.csv (recovery), cross_task_accuracy_{slug}.csv, raw_circuit_logits_{slug}.csv")

        # 4. Plots
        plot_heatmap(recovery_m, tasks, num_formal,
                     f"Cross-Task Normalized Recovery (k* at {TARGET_RECOVERY:.0%} on validation)\n{slug}",
                     "Recovery (circuit - corrupted) / (full - corrupted)",
                     f"cross_task_faithfulness_{slug}_85faith.png")
        plot_dendrogram(recovery_m, tasks, f"Hierarchical Clustering for Cross-Task Recovery\n{slug}",
                        f"dendrogram_cross_task_{slug}.png")

        del model, circuits
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    print("\n" + "=" * 70)
    print("ALL CROSS-TASK FAITHFULNESS EVALUATIONS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
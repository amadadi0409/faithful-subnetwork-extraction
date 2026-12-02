"""
Compares standard EAP (method='EAP', gradient at the clean input) with EAP-IG at 5, 10 and 20 integration steps.
EAP-IG-inputs uses evenly spaced steps (alpha = k/steps for k = 0..steps-1), not Gauss-Legendre quadrature.
For each seed, attribution runs on a different random subset of the discovery split, and every circuit is evaluated on the validation split, so seed spread reflects which examples were used.
Each curve is normalized recovery at edge budgets from 0.1% to 100%, with pruned edge counts recorded at every point.
Saves compare_eap_ig_convergence_{model}_{task}.csv and compare_saturation_{model}_{task}.png.
"""

import os
import gc
from functools import partial
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from eap.graph import Graph
from eap.attribute import attribute
from eap.evaluate import evaluate_graph, evaluate_baseline
import config
import circuit_utils as cu

BATCH_SIZE = 8
METHODS = [("EAP", 1), ("EAP-IG-inputs", 5), ("EAP-IG-inputs", 10), ("EAP-IG-inputs", 20)]
SEEDS = [42, 123, 456]
N_ATTR = 100          # discovery examples used for attribution per seed
EDGE_FRACTIONS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
COLORS = {"EAP_1step": "#d62728", "EAP_IG_5steps": "#1f77b4", "EAP_IG_10steps": "#2ca02c", "EAP_IG_20steps": "#9467bd"}


def method_tag(method, steps):
    return "EAP_1step" if method == "EAP" else f"EAP_IG_{steps}steps"


def method_label(method, steps):
    return "Standard EAP" if method == "EAP" else f"EAP-IG ({steps} steps)"


def attribute_graph(model, method, steps, attr_loader):
    g = Graph.from_model(model)
    kwargs = {"ig_steps": steps} if method != "EAP" else {}
    attribute(model=model, graph=g, dataloader=attr_loader,
              metric=partial(cu.logit_diff, loss=True, mean=True), method=method, **kwargs)
    return g


def recovery_curve(model, graph, val_loader, full_ld, corr_ld):
    total = cu.total_real_edges(graph)
    rec, kept_list = [], []
    for frac in EDGE_FRACTIONS:
        k = min(total, max(1, int(total * frac)))
        kept = cu.apply_greedy(graph, k)
        ld = evaluate_graph(model, graph, val_loader, cu.per_example_logit_diff, quiet=True).numpy()
        rec.append(cu.recovery(ld, full_ld, corr_ld))
        kept_list.append(kept)
    return rec, kept_list, total


def main():
    from huggingface_hub import login
    token = os.environ.get("HF_TOKEN", getattr(config, "HF_TOKEN", None))
    if token:
        login(token=token)

    for model_name in config.MODELS:
        slug = cu.model_slug(model_name)
        disc_csv = cu.split_path(slug, "discovery")
        val_csv = cu.split_path(slug, "val")
        print(f"\n{'='*70}\nEAP vs EAP-IG: {model_name}\n(attribution: {disc_csv}, evaluation: {val_csv})\n{'='*70}", flush=True)
        model = cu.load_model(model_name)

        for task in cu.tasks():
            print(f"\n--- Task: {task.upper()} ---", flush=True)
            disc = cu.EAPDataset(disc_csv, task_filter=task)
            val_loader = cu.EAPDataset(val_csv, task_filter=task).to_dataloader(BATCH_SIZE)
            if len(disc) == 0 or len(val_loader.dataset) == 0:
                raise ValueError(f"No discovery or validation rows for task '{task}' ({slug})")

            with torch.no_grad():
                full_ld = evaluate_baseline(model, val_loader, cu.per_example_logit_diff, quiet=True).numpy()
                corr_ld = evaluate_baseline(model, val_loader, cu.per_example_logit_diff, run_corrupted=True, quiet=True).numpy()

            curves = {method_tag(m, s): [] for m, s in METHODS}
            kept_by_method = {method_tag(m, s): [] for m, s in METHODS}
            total = None
            for seed in SEEDS:
                # A different subset of discovery examples per seed (same subset for every method)
                rng = np.random.default_rng(seed)
                idx = rng.choice(len(disc), size=min(N_ATTR, len(disc)), replace=False)
                attr_loader = cu.EAPDataset(disc.df.iloc[sorted(idx)].to_dict("records")).to_dataloader(1)
                for method, steps in METHODS:
                    tag = method_tag(method, steps)
                    print(f"  seed {seed}: {method_label(method, steps)}...", flush=True)
                    torch.manual_seed(seed)
                    g = attribute_graph(model, method, steps, attr_loader)
                    with torch.no_grad():
                        rec, kept, total = recovery_curve(model, g, val_loader, full_ld, corr_ld)
                    curves[tag].append(rec)
                    kept_by_method[tag].append(kept)
                    del g
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            rows = []
            for i, frac in enumerate(EDGE_FRACTIONS):
                row = {"Edge_Percentage": 100.0 * frac, "Edges_Requested": min(total, max(1, int(total * frac)))}
                for tag in curves:
                    vals = np.array(curves[tag])[:, i]
                    row[f"{tag}_Mean"] = float(np.mean(vals))
                    row[f"{tag}_Std"] = float(np.std(vals))
                    row[f"{tag}_Edges_After_Prune_Mean"] = float(np.mean(np.array(kept_by_method[tag])[:, i]))
                rows.append(row)
            out_csv = f"compare_eap_ig_convergence_{slug}_{task}.csv"
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(f"  [✓] Saved {out_csv}")

            pct = [100.0 * f for f in EDGE_FRACTIONS]
            plt.figure(figsize=(9, 5.5))
            for method, steps in METHODS:
                tag = method_tag(method, steps)
                m = np.array(curves[tag])
                mean, std = m.mean(0), m.std(0)
                plt.plot(pct, mean, marker="o" if method == "EAP" else "s", color=COLORS[tag],
                         label=method_label(method, steps), alpha=0.9)
                plt.fill_between(pct, mean - std, mean + std, color=COLORS[tag], alpha=0.15)
            plt.axhline(y=1.0, color="gray", linestyle="--", alpha=0.7)
            plt.xscale("log")
            plt.xlabel("Percentage of Total Edges Requested (%, log scale)", fontsize=11)
            plt.ylabel("Normalized recovery (validation)", fontsize=11)
            plt.title(f"EAP vs EAP-IG ({len(SEEDS)} discovery subsets, ±1 std)\n{slug} | Task: {task.upper()}", fontsize=12)
            plt.legend(frameon=True, facecolor="white", framealpha=0.9)
            plt.grid(True, which="both", alpha=0.3)
            plt.tight_layout()
            out_png = f"compare_saturation_{slug}_{task}.png"
            plt.savefig(out_png, dpi=300)
            plt.close("all")
            print(f"  [✓] Saved {out_png}")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    print("\n" + "=" * 70)
    print("ALL EAP VS EAP-IG CONVERGENCE RUNS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
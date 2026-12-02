"""
Tests whether the Comparison circuit still works when the probability wording is swapped for three non-probability domains (fill rate, score value, load level) with the same numbers and sentence structure.
It uses 250 pairs per domain and evaluates the circuit at its real k* from optimal_thresholds_{model}.json, and stops with an error if that file or the comparison entry is missing (no silent fallback to 1000 edges).
It also evaluates the fixed 1000-edge circuit for comparison.
Results are normalized recovery, (circuit - corrupted) / (full - corrupted), with circuit accuracy and 95% bootstrap intervals, computed per example with the padding-safe metric.
Saves lexical_control_results.csv and lexical_control_transfer_{model}.png.
"""

import os
import gc
import json
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from eap.graph import Graph
from eap.evaluate import evaluate_graph, evaluate_baseline
import config
import circuit_utils as cu

BATCH_SIZE = 8
FIXED_N = 1000
SAMPLES_PER_DOMAIN = 250
SEED = 42

# Syntactically matched control templates
# Canonical Prob: "Event A has a {pa}% probability. Event B is the complement of A, with a {pb}% probability. The more likely event is Event"
CONTROL_DOMAINS = {
    "fill_rate": {
        "name": "Container Fill Rate",
        "clean": "Box A has a {pa}% fill rate. Box B is the complement of A, with a {pb}% fill rate. The more full box is Box",
        "corr": "Box A has a {pb}% fill rate. Box B is the complement of A, with a {pa}% fill rate. The more full box is Box",
    },
    "score_value": {
        "name": "Item Score Value",
        "clean": "Item A has a {pa}% score value. Item B is the complement of A, with a {pb}% score value. The higher score item is Item",
        "corr": "Item A has a {pb}% score value. Item B is the complement of A, with a {pa}% score value. The higher score item is Item",
    },
    "load_level": {
        "name": "Tank Load Level",
        "clean": "Tank A has a {pa}% load level. Tank B is the complement of A, with a {pb}% load level. The higher level tank is Tank",
        "corr": "Tank A has a {pb}% load level. Tank B is the complement of A, with a {pa}% load level. The higher level tank is Tank",
    },
}

METRICS = [cu.per_example_logit_diff, cu.per_example_correct]


def resolve_token_id(tokenizer, prompt, answer_text):
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + answer_text, add_special_tokens=False)
    if len(full_ids) > len(prompt_ids):
        return full_ids[len(prompt_ids)]
    return tokenizer.encode(answer_text, add_special_tokens=False)[-1]


def generate_domain_dataset(tokenizer, domain_key, count=SAMPLES_PER_DOMAIN, seed=SEED):
    """Same seed for every domain, so all three domains use exactly the same numbers."""
    rng = random.Random(seed)
    domain = CONTROL_DOMAINS[domain_key]
    samples = []
    while len(samples) < count:
        pa = rng.randint(5, 40)
        pb = 100 - pa
        if rng.random() > 0.5:
            pa, pb = pb, pa
        corr_ans = "A" if pa > pb else "B"
        incorr_ans = "B" if pa > pb else "A"
        clean = domain["clean"].format(pa=pa, pb=pb)
        corrupted = domain["corr"].format(pa=pa, pb=pb)
        samples.append({
            "clean": clean,
            "corrupted": corrupted,
            "correct_idx": resolve_token_id(tokenizer, clean, f" {corr_ans}"),
            "incorrect_idx": resolve_token_id(tokenizer, clean, f" {incorr_ans}"),
            "domain": domain_key,
        })
    return samples


def evaluate_domain(model, graph, k_kstar, loader):
    """Full, corrupted, k* circuit and fixed-1000 circuit on one domain, all per example."""
    full_ld, full_acc = evaluate_baseline(model, loader, METRICS, quiet=True)
    corr_ld, corr_acc = evaluate_baseline(model, loader, METRICS, run_corrupted=True, quiet=True)
    out = {"full": (full_ld.numpy(), full_acc.numpy(), None), "corrupted": (corr_ld.numpy(), corr_acc.numpy(), None)}
    for label, k in [("kstar", k_kstar), ("fixed", FIXED_N)]:
        kept = cu.apply_greedy(graph, k)
        ld, acc = evaluate_graph(model, graph, loader, METRICS, quiet=True)
        out[label] = (ld.numpy(), acc.numpy(), kept)
    return out


def main():
    from huggingface_hub import login
    token = os.environ.get("HF_TOKEN", getattr(config, "HF_TOKEN", None))
    if token:
        login(token=token)

    all_results = []

    for model_name in config.MODELS:
        slug = cu.model_slug(model_name)
        print(f"\n{'='*70}\nStrict Minimal-Pair Control Analysis: {model_name}\n{'='*70}")

        graph_path = f"probability_graph_full_{slug}_comparison.pt"
        if not os.path.exists(graph_path):
            raise FileNotFoundError(f"{graph_path} not found. Run run_eap_ig.py first.")
        json_path = f"optimal_thresholds_{slug}.json"
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"{json_path} not found. Run cross_task_faithfulness.py first.")
        with open(json_path) as f:
            thresholds = json.load(f)
        if "comparison" not in thresholds:
            raise KeyError(f"'comparison' missing from {json_path}")
        k_kstar = int(thresholds["comparison"])

        model = cu.load_model(model_name)
        g = Graph.from_pt(graph_path)
        names, rec_k, rec_f = [], [], []

        for d_key, d_info in CONTROL_DOMAINS.items():
            print(f"\n  Domain: {d_info['name']} ({d_key})")
            data = generate_domain_dataset(model.tokenizer, d_key, count=SAMPLES_PER_DOMAIN, seed=SEED)
            loader = cu.EAPDataset(data).to_dataloader(BATCH_SIZE)
            with torch.no_grad():
                res = evaluate_domain(model, g, k_kstar, loader)
            full_ld, full_acc, _ = res["full"]
            corr_ld, corr_acc, _ = res["corrupted"]

            row = {"Model": slug, "Domain_Key": d_key, "Domain_Name": d_info["name"], "N_Pairs": len(data),
                   "Full_Logit_Diff": float(np.mean(full_ld)), "Corrupted_Logit_Diff": float(np.mean(corr_ld)),
                   "Full_Accuracy": float(np.mean(full_acc))}
            for label, col in [("kstar", "Circuit_KStar"), ("fixed", "Circuit_Fixed")]:
                ld, acc, kept = res[label]
                rec = cu.recovery(ld, full_ld, corr_ld)
                lo, hi = cu.bootstrap_recovery(ld, full_ld, corr_ld)
                row.update({
                    f"{col}_Edges_Requested": k_kstar if label == "kstar" else FIXED_N,
                    f"{col}_Edges_After_Prune": kept,
                    f"{col}_Logit_Diff": float(np.mean(ld)),
                    f"{col}_Recovery": rec, f"{col}_Recovery_CI_Low": lo, f"{col}_Recovery_CI_High": hi,
                    f"{col}_Accuracy": float(np.mean(acc)),
                })
                print(f"    {label:<6} circuit ({kept:,} edges after pruning): recovery={rec:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
                      f"acc={np.mean(acc):.1%}")
            print(f"    full model: LD={np.mean(full_ld):+.3f}  acc={np.mean(full_acc):.1%} | corrupted LD={np.mean(corr_ld):+.3f}")
            all_results.append(row)
            names.append(d_info["name"])
            rec_k.append(row["Circuit_KStar_Recovery"])
            rec_f.append(row["Circuit_Fixed_Recovery"])

        # Plot
        x = np.arange(len(names))
        width = 0.35
        plt.figure(figsize=(8, 5))
        plt.bar(x - width / 2, rec_k, width, label=f"k* circuit ({k_kstar:,} requested)", color="#1f77b4")
        plt.bar(x + width / 2, rec_f, width, label=f"Fixed circuit ({FIXED_N} requested)", color="#2ca02c")
        plt.axhline(y=1.0, color="gray", linestyle="--", alpha=0.7, label="Full model")
        plt.axhline(y=0.0, color="black", linestyle="-", alpha=0.3)
        plt.xticks(x, names, fontsize=10)
        plt.ylabel("Normalized recovery", fontsize=11)
        plt.title(f"Minimal-Pair Control Transfer\n{slug} (Comparison circuit on non-probability domains)", fontsize=12)
        plt.legend(frameon=True, facecolor="white", framealpha=0.9)
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        out_png = f"lexical_control_transfer_{slug}.png"
        plt.savefig(out_png, dpi=300)
        plt.close()
        print(f"\n  [✓] Saved {out_png}")

        del model, g
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    pd.DataFrame(all_results).to_csv("lexical_control_results.csv", index=False)
    print("\n" + "=" * 70)
    print("ALL MINIMAL-PAIR CONTROL EVALUATIONS COMPLETED")
    print("=" * 70)
    print("Saved lexical_control_results.csv")


if __name__ == "__main__":
    main()
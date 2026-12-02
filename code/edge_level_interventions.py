"""
Tests the extracted circuits at the edge level on the held-out test split.
For sufficiency it compares the circuit to random circuits of the same size, and for necessity it removes the circuit, the top-scoring edges outside it, or matched random edges.
It also runs a same-answer control where the corrupted prompt changes the numbers but keeps the same answer token.
Results are reported as normalized recovery with bootstrap intervals, using the k* values in optimal_thresholds_{model}.json.
Saves edge_interventions_{model}.csv.
"""

import os
import gc
import re
import json
import random
import numpy as np
import pandas as pd
import torch
from eap.graph import Graph
from eap.evaluate import evaluate_graph, evaluate_baseline
import config
import circuit_utils as cu

BATCH_SIZE = 8
N_RANDOM = 5
EVAL_SPLIT = "test_id"
SEED = 42


# Edge masks. All return bool tensors shaped like graph.in_graph.
def circuit_mask(graph, k):
    """The EAP-IG circuit at budget k, after pruning."""
    cu.apply_greedy(graph, k)
    return graph.in_graph.clone()


def random_connected_mask(graph, target_edges, seed):
    """A circuit built by the same greedy procedure from random scores, grown until its
    PRUNED size reaches target_edges (the pruned size of the real circuit). Random edges
    often have no path back to the input and get pruned, so using the same requested
    budget would give a much smaller, unfairly weak control. Graph scores are restored
    afterwards. Returns (mask, edges_after_prune)."""
    saved = graph.scores.clone()
    gen = torch.Generator().manual_seed(seed)
    graph.scores[:] = torch.rand(graph.scores.shape, generator=gen) * graph.real_edge_mask
    total = cu.total_real_edges(graph)
    try:
        budget = target_edges
        kept = cu.apply_greedy(graph, budget)
        while kept < target_edges and budget < total:
            budget = min(total, int(budget * 1.05) + 1)
            kept = cu.apply_greedy(graph, budget)
        mask = graph.in_graph.clone()
    finally:
        graph.scores[:] = saved
    return mask, kept


def omitted_top_edges(graph, circ):
    """The |circ| highest-|score| real edges that are NOT in the circuit."""
    n = int(circ.sum())
    scores = graph.scores.abs().clone().float()
    available = graph.real_edge_mask & ~circ
    if int(available.sum()) < n:
        raise ValueError(f"Only {int(available.sum())} non-circuit edges, need {n}")
    scores[~available] = -float("inf")
    top = torch.topk(scores.flatten(), n).indices
    removed = torch.zeros(scores.numel(), dtype=torch.bool)
    removed[top] = True
    return removed.view_as(circ)


def matched_random_edges(graph, circ, seed):
    """Random non-circuit edges, matched to the circuit per destination column
    (same child node and q/k/v input). Returns (mask, shortfall) where shortfall
    counts edges that could not be matched because a destination had too few
    non-circuit edges."""
    gen = torch.Generator().manual_seed(seed)
    real = graph.real_edge_mask
    removed = torch.zeros_like(circ)
    shortfall = 0
    counts = circ.sum(0)
    for col in torch.nonzero(counts).flatten().tolist():
        need = int(counts[col])
        pool = torch.nonzero(real[:, col] & ~circ[:, col]).flatten()
        take = min(need, len(pool))
        shortfall += need - take
        if take:
            pick = pool[torch.randperm(len(pool), generator=gen)[:take]]
            removed[pick, col] = True
    return removed, shortfall


def keep_all_except(graph, removed):
    return graph.real_edge_mask & ~removed


# Same-answer corruptions (canonical templates in create_expanded_dataset.py).
# If those templates change, update these patterns; rows that don't match are skipped
# and counted, so a template change shows up as a large skip count, not silent errors.
COMPARISON_RE = re.compile(r"(\d+)% probability\. Event B is the complement of A, with a (\d+)% probability")
LOGIC_RE = re.compile(r"\((\d+) > (\d+)\)")
COMPLEMENT_RE = re.compile(r"P\(A\) = 0\.(\d+), then P\(not A\) = 1\.0 - 0\.(\d+) = 0\.$")
SUMMATION_RE = re.compile(r"0\.(\d+) \+ 0\.(\d+) = 0\.$")


def _replace_spans(text, spans_and_values):
    """Replace regex group spans (right to left so earlier offsets stay valid)."""
    for (start, end), value in sorted(spans_and_values, key=lambda x: -x[0][0]):
        text = text[:start] + str(value) + text[end:]
    return text


def _first_digit(value, digits):
    return str(value).zfill(digits)[0]


def same_answer_corruption(task, clean, rng):
    """Returns a corrupted prompt with different numbers but the same predicted answer token,
    or None if the prompt does not allow one. For complement/summation the predicted token is
    the first digit after "0.", so the alternative keeps that digit and changes the numbers.
    Number rules (no trailing zeros, digit counts) match create_expanded_dataset.py."""
    if task == "comparison":
        m = COMPARISON_RE.search(clean)
        if not m:
            return None
        pa, pb = int(m.group(1)), int(m.group(2))
        # stay inside the in-distribution range (5-95) used by create_expanded_dataset.py
        cands = [x for x in range(5, 96)
                 if x != pa and (x > 100 - x) == (pa > pb)
                 and len(str(x)) == len(str(pa)) and len(str(100 - x)) == len(str(pb))]
        if not cands:
            return None
        x = rng.choice(cands)
        return _replace_spans(clean, [(m.span(1), x), (m.span(2), 100 - x)])

    if task == "logic":
        m = LOGIC_RE.search(clean)
        if not m:
            return None
        px, py = int(m.group(1)), int(m.group(2))
        # same digit counts (so tokenization length matches), clipped to the 5-95 training range
        lo_x, hi_x = max(10 ** (len(str(px)) - 1), 5), min(10 ** len(str(px)) - 1, 95)
        lo_y, hi_y = max(10 ** (len(str(py)) - 1), 5), min(10 ** len(str(py)) - 1, 95)
        if lo_x > hi_x or lo_y > hi_y:
            return None
        for _ in range(200):
            nx, ny = rng.randint(lo_x, hi_x), rng.randint(lo_y, hi_y)
            if (nx, ny) != (px, py) and (nx > ny) == (px > py) and abs(nx - ny) >= 10:
                return _replace_spans(clean, [(m.span(1), nx), (m.span(2), ny)])
        return None

    if task == "complement":
        m = COMPLEMENT_RE.search(clean)
        if not m or m.group(1) != m.group(2):
            return None
        d = len(m.group(1))
        top, a = 10 ** d, int(m.group(1))
        cands = [x for x in range(1, top)
                 if x != a and x % 10 and _first_digit(top - x, d) == _first_digit(top - a, d)]
        if not cands:
            return None
        x = str(rng.choice(cands)).zfill(d)
        return _replace_spans(clean, [(m.span(1), x), (m.span(2), x)])

    if task == "summation":
        m = SUMMATION_RE.search(clean)
        if not m or len(m.group(1)) != len(m.group(2)):
            return None
        d = len(m.group(1))
        top, a, b = 10 ** d, int(m.group(1)), int(m.group(2))
        target = _first_digit(a + b, d)
        for _ in range(500):
            x, y = rng.randint(1, top - 1), rng.randint(1, top - 1)
            s = x + y
            if ((x, y) != (a, b) and x % 10 and y % 10 and s < top and s % 10
                    and s >= top // 10 and _first_digit(s, d) == target):
                return _replace_spans(clean, [(m.span(1), str(x).zfill(d)), (m.span(2), str(y).zfill(d))])
        return None

    return None


def build_same_answer_rows(df, task, tokenizer, seed=SEED):
    """Same-answer rows with clean labels. Keeps only pairs whose clean and corrupted
    prompts tokenize to the same length (required by evaluate_graph)."""
    rng = random.Random(seed)
    rows, skipped = [], 0
    for _, r in df.iterrows():
        corr = same_answer_corruption(task, r["clean"], rng)
        if corr is None or len(tokenizer.encode(corr)) != len(tokenizer.encode(r["clean"])):
            skipped += 1
            continue
        rows.append({"clean": r["clean"], "corrupted": corr,
                     "correct_idx": r["correct_idx"], "incorrect_idx": r["incorrect_idx"], "task": task})
    return rows, skipped


# Evaluation helpers
METRICS = [cu.per_example_logit_diff, cu.per_example_correct]


def eval_baselines(model, loader):
    full_ld, full_acc = evaluate_baseline(model, loader, METRICS, quiet=True)
    corr_ld, corr_acc = evaluate_baseline(model, loader, METRICS, run_corrupted=True, quiet=True)
    return full_ld.numpy(), full_acc.numpy(), corr_ld.numpy(), corr_acc.numpy()


def eval_mask(model, graph, mask, loader):
    graph.in_graph[:] = mask
    ld, acc = evaluate_graph(model, graph, loader, METRICS, quiet=True)  # prunes the graph first
    return ld.numpy(), acc.numpy(), int(graph.count_included_edges())


def summarize(row_base, condition, ld, acc, full_ld, corr_ld, n_edges, seed=None, extra=None):
    lo, hi = cu.bootstrap_recovery(ld, full_ld, corr_ld)
    row = dict(row_base, Condition=condition, Seed=seed, Edges_After_Prune=n_edges,
               Mean_Logit_Diff=float(np.mean(ld)), Accuracy=float(np.mean(acc)),
               Recovery=cu.recovery(ld, full_ld, corr_ld), Recovery_CI_Low=lo, Recovery_CI_High=hi)
    if extra:
        row.update(extra)
    return row


# Main
def main():
    from huggingface_hub import login
    token = os.environ.get("HF_TOKEN", getattr(config, "HF_TOKEN", None))
    if token:
        login(token=token)

    for model_name in config.MODELS:
        slug = cu.model_slug(model_name)
        print(f"\n{'='*70}\nEdge-Level Interventions: {model_name}\n{'='*70}")

        json_path = f"optimal_thresholds_{slug}.json"
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"{json_path} not found. Run cross_task_faithfulness.py first.")
        with open(json_path) as f:
            thresholds = json.load(f)

        eval_csv = cu.split_path(slug, EVAL_SPLIT)
        model = cu.load_model(model_name)
        rows = []

        for task in cu.tasks():
            if task not in thresholds:
                raise KeyError(f"Task '{task}' missing from {json_path}")
            k = int(thresholds[task])
            graph_path = f"probability_graph_full_{slug}_{task}.pt"
            if not os.path.exists(graph_path):
                raise FileNotFoundError(f"{graph_path} not found. Run run_eap_ig.py first.")

            ds = cu.EAPDataset(eval_csv, task_filter=task)
            loader = ds.to_dataloader(BATCH_SIZE)
            g = Graph.from_pt(graph_path)
            base = {"Model": slug, "Task": task, "Split": EVAL_SPLIT,
                    "K_Requested": k, "N_Examples": len(ds)}
            print(f"\n--- {task} (k*={k:,}, {len(ds)} examples) ---")

            with torch.no_grad():
                full_ld, full_acc, corr_ld, corr_acc = eval_baselines(model, loader)
            n_real = cu.total_real_edges(g)
            rows.append(summarize(base, "full", full_ld, full_acc, full_ld, corr_ld, n_real))
            rows.append(summarize(base, "corrupted", corr_ld, corr_acc, full_ld, corr_ld, 0))

            with torch.no_grad():
                # Sufficiency: keep ONLY these edges, everything else gets corrupted activations.
                # Random circuits are built by the same greedy search from random scores and grown
                # to the circuit's pruned size, so they're equally connected and equally big.
                circ = circuit_mask(g, k)
                ld, acc, n = eval_mask(model, g, circ, loader)
                circ = g.in_graph.clone()  # exactly the evaluated (pruned) circuit
                rows.append(summarize(base, "circuit", ld, acc, full_ld, corr_ld, n))
                print(f"  circuit             recovery={rows[-1]['Recovery']:+.3f}  ({n:,} edges)")

                circuit_size = int(circ.sum())
                for s in range(N_RANDOM):
                    m, _ = random_connected_mask(g, circuit_size, seed=SEED + s)
                    ld, acc, n = eval_mask(model, g, m, loader)
                    rows.append(summarize(base, "random_connected", ld, acc, full_ld, corr_ld, n, seed=SEED + s))
                print(f"  random_connected    recovery={np.mean([r['Recovery'] for r in rows if r['Task']==task and r['Condition']=='random_connected']):+.3f} (mean of {N_RANDOM})")

                # Necessity: keep everything EXCEPT these edges. Here recovery is the performance
                # that remains after removal, so low recovery = the removed edges were necessary.
                # Matched random edges have the same count per destination (child node + q/k/v).
                ld, acc, n = eval_mask(model, g, keep_all_except(g, circ), loader)
                rows.append(summarize(base, "minus_circuit", ld, acc, full_ld, corr_ld, n))
                print(f"  minus_circuit       recovery={rows[-1]['Recovery']:+.3f}")

                ld, acc, n = eval_mask(model, g, keep_all_except(g, omitted_top_edges(g, circ)), loader)
                rows.append(summarize(base, "minus_omitted_top", ld, acc, full_ld, corr_ld, n))
                print(f"  minus_omitted_top   recovery={rows[-1]['Recovery']:+.3f}")

                for s in range(N_RANDOM):
                    removed, shortfall = matched_random_edges(g, circ, seed=SEED + s)
                    ld, acc, n = eval_mask(model, g, keep_all_except(g, removed), loader)
                    rows.append(summarize(base, "minus_matched_rand", ld, acc, full_ld, corr_ld, n,
                                          seed=SEED + s, extra={"Match_Shortfall": shortfall}))
                print(f"  minus_matched_rand  recovery={np.mean([r['Recovery'] for r in rows if r['Task']==task and r['Condition']=='minus_matched_rand']):+.3f} (mean of {N_RANDOM})")

                # Same-answer control: corrupted prompts change the numbers but keep the answer.
                # If the circuit carries the answer-relevant computation, keeping only the circuit
                # should stay close to the full model here. Reported as raw logit diffs because
                # clean and corrupted share an answer, so the recovery denominator is near zero.
                sa_rows, skipped = build_same_answer_rows(ds.df, task, model.tokenizer)
                if sa_rows:
                    sa_loader = cu.EAPDataset(sa_rows).to_dataloader(BATCH_SIZE)
                    sa_full, sa_full_acc, sa_corr, sa_corr_acc = eval_baselines(model, sa_loader)
                    sa_ld, sa_acc, n = eval_mask(model, g, circ, sa_loader)
                    sa_base = dict(base, N_Examples=len(sa_rows), Same_Answer_Skipped=skipped)
                    for cond, vals, accs, ne in [("same_answer_full", sa_full, sa_full_acc, n_real),
                                                 ("same_answer_corrupted", sa_corr, sa_corr_acc, 0),
                                                 ("same_answer_circuit", sa_ld, sa_acc, n)]:
                        rows.append(dict(sa_base, Condition=cond, Seed=None, Edges_After_Prune=ne,
                                         Mean_Logit_Diff=float(np.mean(vals)), Accuracy=float(np.mean(accs)),
                                         Recovery=None, Recovery_CI_Low=None, Recovery_CI_High=None))
                    print(f"  same_answer: full LD={np.mean(sa_full):+.2f}  corrupted LD={np.mean(sa_corr):+.2f}  "
                          f"circuit LD={np.mean(sa_ld):+.2f}  ({len(sa_rows)} pairs, {skipped} skipped)")
                else:
                    print(f"  same_answer: not possible for this task ({skipped} rows skipped)")

            del g
            gc.collect()

        out_csv = f"edge_interventions_{slug}.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"\n  [✓] Saved {out_csv}")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    print("\n" + "=" * 70)
    print("ALL EDGE-LEVEL INTERVENTIONS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
"""
Runs Edge Attribution Patching with Integrated Gradients (EAP-IG) on the
DISCOVERY split (D_disc) to attribute importance scores to the computation graph.

Outputs per model per task:
- probability_graph_full_{model}_{task}.pt (Serialized attributed graph)
- edges_data_{model}_{task}.csv (Ranked edge table)
"""

import os
import sys
import gc
from functools import partial
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformer_lens import HookedTransformer
from eap.graph import Graph
from eap.attribute import attribute
from huggingface_hub import login
import config

BATCH_SIZE = 1       
IG_STEPS = 5        # 5 evenly spaced integration steps (alpha = k/5, k = 0..4)
SEED = 42

def collate_EAP(xs):
    clean, corrupted, labels = zip(*xs)
    return list(clean), list(corrupted), torch.tensor(labels, dtype=torch.long)

class EAPDataset(Dataset):
    def __init__(self, filepath, task_filter="all"):
        self.df = pd.read_csv(filepath)
        if task_filter != "all":
            self.df = self.df[self.df['task'] == task_filter]
            
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, index):
        row = self.df.iloc[index]
        return row['clean'], row['corrupted'], [row['correct_idx'], row['incorrect_idx']]
        
    def to_dataloader(self, batch_size: int = 1):
        return DataLoader(self, batch_size=batch_size, collate_fn=collate_EAP, shuffle=False)

def logit_diff(logits, clean_tokens, corrupted_tokens, labels, mean=True, loss=False):
    """
    Computes pairwise logit difference: logit(correct) - logit(incorrect).
    When loss=True, returns -logit_diff for gradient backpropagation.
    """
    final_logits = logits[:, -1, :] 
    good_bad_logits = torch.gather(final_logits, -1, labels.to(final_logits.device))
    diff = good_bad_logits[:, 0] - good_bad_logits[:, 1]
    if loss:
        diff = -diff
    if mean:
        diff = diff.mean()
    return diff

def export_graph_to_csv(graph, output_csv):
    """Exports all graph edges sorted by absolute attribution score."""
    rows = []
    for edge in graph.edges.values():
        if edge.score is not None:
            score = float(edge.score.item()) if isinstance(edge.score, torch.Tensor) else float(edge.score)
        else:
            score = 0.0
        rows.append({
            "source": edge.parent.name,
            "target": edge.child.name,
            "score": score,
            "abs_score": abs(score)
        })
    df = pd.DataFrame(rows).sort_values(by="abs_score", ascending=False)
    df.to_csv(output_csv, index=False)

def main():
    # 1. Deterministic Seeding
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # 2. Authentication
    token = os.environ.get("HF_TOKEN", getattr(config, "HF_TOKEN", None))
    if token:
        print("Logging into Hugging Face...", flush=True)
        login(token=token)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})", flush=True)

    for model_name in config.MODELS:
        model_slug = model_name.split("/")[-1]
        print(f"\n{'='*70}\nRunning EAP-IG for: {model_name}\n{'='*70}", flush=True)
        
        # Strictly use the Discovery (Train) split
        csv_path = f"probability_discovery_{model_slug}.csv"

        if not os.path.exists(csv_path):
            print(f"[!] ERROR: {csv_path} not found. Run create_expanded_dataset.py first.", flush=True)
            continue

        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

        try:
            model = HookedTransformer.from_pretrained_no_processing(
                model_name,
                device=device,
                dtype=dtype,
                fold_ln=False,
                center_writing_weights=False,
                center_unembed=False,
                trust_remote_code=True
            )
        except Exception as e:
            print(f"[!] Failed to load {model_name}: {e}", flush=True)
            continue

        if model.tokenizer.pad_token is None:
            model.tokenizer.pad_token = model.tokenizer.eos_token
            model.cfg.pad_token_id = model.tokenizer.pad_token_id
        model.tokenizer.padding_side = "left"

        # EAP-IG Specific Graph Expansions
        model.cfg.use_split_qkv_input = True
        model.cfg.use_attn_result = True
        model.cfg.use_hook_mlp_in = True
        model.cfg.ungroup_grouped_query_attention = True 

        for task in config.TASKS:
            if task == "all": 
                continue
            
            print(f"\n--- Task: {task.upper()} ---", flush=True)
            ds = EAPDataset(csv_path, task_filter=task)
            if len(ds) == 0:
                print(f"  [!] No discovery data for task '{task}'. Skipping.")
                continue
                
            dataloader = ds.to_dataloader(BATCH_SIZE)
            g = Graph.from_model(model)
            
            torch.cuda.empty_cache()
            
            print(f"  Attributing edges using EAP-IG ({IG_STEPS} steps on {len(ds)} pairs)...", flush=True)
            attribute(
                model=model,
                graph=g,
                dataloader=dataloader, 
                metric=partial(logit_diff, loss=True, mean=True), 
                method='EAP-IG-inputs',
                ig_steps=IG_STEPS
            )

            out_pt = f"probability_graph_full_{model_slug}_{task}.pt"
            out_csv = f"edges_data_{model_slug}_{task}.csv"
            
            g.to_pt(out_pt)
            export_graph_to_csv(g, out_csv)
            print(f"  [✓] Saved {out_pt} ({len(g.edges)} edges)", flush=True)
            print(f"  [✓] Saved {out_csv}", flush=True)

            del g, dataloader, ds
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    print("\n" + "="*70)
    print("ALL EAP-IG DISCOVERY RUNS COMPLETED")
    print("="*70)

if __name__ == "__main__":
    main()
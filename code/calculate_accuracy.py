"""
Script: calculate_accuracy.py
Evaluates full-model baseline performance on the held-out test sets.

Computes:
1. Pairwise Accuracy: logit(correct) > logit(incorrect)
2. Raw Clean Logit Difference: logit(correct) - logit(incorrect) (mean ± std)
3. Evaluates across Held-out ID, Paraphrase, and Numerical OOD test suites.

Outputs:
- accuracy_summary.csv (Full-model baseline table for paper rebuttal)
"""

import os
import gc
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformer_lens import HookedTransformer
from huggingface_hub import login
from config import MODELS, HF_TOKEN, TASKS

BATCH_SIZE = 8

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
    
    def to_dataloader(self, batch_size: int = 8):
        return DataLoader(self, batch_size=batch_size, collate_fn=collate_EAP, shuffle=False)

def evaluate_split(model, csv_path, split_name, device):
    """Evaluates accuracy and logit differences across all tasks in a dataset split."""
    if not os.path.exists(csv_path):
        return []

    split_results = []
    
    for task in TASKS:
        if task == "all":
            continue
            
        ds = EAPDataset(csv_path, task_filter=task)
        if len(ds) == 0:
            continue
            
        dataloader = ds.to_dataloader(BATCH_SIZE)
        correct_count = 0
        total_count = 0
        all_logit_diffs = []
        
        with torch.no_grad():
            for clean_texts, _, labels in dataloader:
                logits = model(clean_texts)
                final_logits = logits[:, -1, :]
                
                labels = labels.to(device)
                good_bad = torch.gather(final_logits, -1, labels)
                
                # Logit difference: correct - incorrect (cast to float32 before numpy conversion)
                diffs = (good_bad[:, 0] - good_bad[:, 1]).float().cpu().numpy()
                all_logit_diffs.extend(diffs)
                
                # Accuracy: correct logit > incorrect logit
                correct_count += (good_bad[:, 0] > good_bad[:, 1]).sum().item()
                total_count += len(clean_texts)
        
        acc = correct_count / total_count if total_count > 0 else 0
        mean_diff = float(np.mean(all_logit_diffs)) if all_logit_diffs else 0.0
        std_diff = float(np.std(all_logit_diffs)) if all_logit_diffs else 0.0
        
        print(f"    [{split_name.upper()}] Task '{task:<12}': Acc = {acc:6.1%} ({correct_count:3d}/{total_count:3d}) | LogitDiff = {mean_diff:+.2f} ± {std_diff:.2f}")
        
        split_results.append({
            "Split": split_name,
            "Task": task,
            "Accuracy": acc,
            "Correct": correct_count,
            "Total": total_count,
            "Mean_Logit_Diff": mean_diff,
            "Std_Logit_Diff": std_diff
        })
        
    return split_results

def main():
    token = os.environ.get("HF_TOKEN", HF_TOKEN)
    if token:
        print("Logging into Hugging Face...", flush=True)
        login(token=token)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})\n")
    
    all_summary_records = []

    for model_name in MODELS:
        model_slug = model_name.split("/")[-1]
        print(f"{'='*75}\nEvaluating Full-Model Baselines: {model_name}\n{'='*75}")
        
        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

        try:
            model = HookedTransformer.from_pretrained_no_processing(
                model_name, device=device,
                dtype=dtype,
                fold_ln=False, center_writing_weights=False, center_unembed=False,
                trust_remote_code=True
            )
            if model.tokenizer.pad_token is None:
                model.tokenizer.pad_token = model.tokenizer.eos_token
                model.cfg.pad_token_id = model.tokenizer.pad_token_id
            model.tokenizer.padding_side = "left"
            
            model.cfg.use_split_qkv_input = True
            model.cfg.use_attn_result = True
            model.cfg.use_hook_mlp_in = True
            model.cfg.ungroup_grouped_query_attention = True
            
        except Exception as e:
            print(f"[!] Failed to load {model_name}: {e}")
            continue

        # Splits to evaluate
        test_suites = [
            ("Test_ID", f"probability_test_id_{model_slug}.csv"),
            ("Test_Paraphrase", f"probability_test_paraphrase_{model_slug}.csv"),
            ("Test_Num_OOD", f"probability_test_num_ood_{model_slug}.csv"),
        ]

        for split_label, csv_file in test_suites:
            if os.path.exists(csv_file):
                print(f"\n  Evaluating Split: {split_label} ({csv_file})")
                records = evaluate_split(model, csv_file, split_label, device)
                for r in records:
                    r["Model"] = model_slug
                    all_summary_records.append(r)
            else:
                fallback_file = f"probability_eval_{model_slug}.csv"
                if split_label == "Test_ID" and os.path.exists(fallback_file):
                    print(f"\n  Evaluating Fallback: {fallback_file}")
                    records = evaluate_split(model, fallback_file, "Eval_Split", device)
                    for r in records:
                        r["Model"] = model_slug
                        all_summary_records.append(r)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    if not all_summary_records:
        print("\n[!] No evaluation records generated.")
        return

    # Save summary CSV
    df = pd.DataFrame(all_summary_records)
    cols = ["Model", "Split", "Task", "Accuracy", "Mean_Logit_Diff", "Std_Logit_Diff", "Correct", "Total"]
    df = df[cols]
    df.to_csv("accuracy_summary.csv", index=False)
    
    print("\n" + "="*75)
    print("ACCURACY & BASELINE SUMMARY TABLE")
    print("="*75)
    print(df.to_string(index=False))
    print("\n[✓] Saved accuracy_summary.csv successfully.")

if __name__ == "__main__":
    main()
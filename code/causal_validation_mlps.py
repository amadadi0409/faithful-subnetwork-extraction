"""
Runs layer-by-layer resample activation patching on the validation split in both directions.
Noising runs the clean prompt and swaps in one layer's corrupted output to test necessity.
Denoising runs the corrupted prompt and swaps in one layer's clean output to test sufficiency.
Both are divided by the clean minus corrupted logit difference, so 1.0 means the full gap.
Saves causal_intervention_effects_{model}_{task}.csv and causal_importance_mlp_vs_attn_{model}_{task}.png.
"""

import os
import gc
import torch
import pandas as pd
import matplotlib.pyplot as plt
from functools import partial
from torch.utils.data import Dataset, DataLoader
from transformer_lens import HookedTransformer
from huggingface_hub import login
from config import MODELS, HF_TOKEN, TASKS

BATCH_SIZE = 8
MAX_SAMPLES = 400

HOOK_FILTER = lambda n: "hook_attn_out" in n or "hook_mlp_out" in n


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


def logit_diff(logits, labels):
    """Mean pairwise logit difference over the batch: logit(correct) - logit(incorrect)."""
    final_logits = logits[:, -1, :]
    good_bad_logits = torch.gather(final_logits, -1, labels.to(final_logits.device))
    return (good_bad_logits[:, 0] - good_bad_logits[:, 1]).mean()


def get_aligned_tokens(model, clean_texts, corr_texts, device):
    """Pads clean and corrupted together (left) so they share a length and the
    prediction token is at index -1 for both, which lets activations be swapped."""
    model.tokenizer.padding_side = "left"
    all_texts = list(clean_texts) + list(corr_texts)
    encoded = model.tokenizer(all_texts, padding=True, return_tensors="pt")
    tokens = encoded.input_ids.to(device)
    half = len(clean_texts)
    return tokens[:half], tokens[half:]


def patch_hook(activation, hook, cached_activations):
    """Replaces this layer's output with the cached output from the other run."""
    return cached_activations[hook.name]


def main():
    token = os.environ.get("HF_TOKEN", HF_TOKEN)
    if token:
        print("Logging into Hugging Face...", flush=True)
        login(token=token)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})\n")

    for model_name in MODELS:
        model_slug = model_name.split("/")[-1]

        csv_path = f"probability_val_{model_slug}.csv"
        if not os.path.exists(csv_path):
            print(f"[!] {csv_path} not found. Run create_expanded_dataset.py first. Skipping.")
            continue

        print(f"\n{'='*70}\nCausal Activation Patching (both directions): {model_name}\n{'='*70}")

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

            n_layers = model.cfg.n_layers
        except Exception as e:
            print(f"[!] Failed to load {model_name}: {e}")
            continue

        for task in TASKS:
            if task == "all":
                continue

            ds = EAPDataset(csv_path, task_filter=task)
            if len(ds) == 0:
                continue

            out_png = f"causal_importance_mlp_vs_attn_{model_slug}_{task}.png"
            out_csv = f"causal_intervention_effects_{model_slug}_{task}.csv"
            dataloader = ds.to_dataloader(BATCH_SIZE)

            total_clean_diff, total_corr_diff = 0.0, 0.0
            # Noising: drop from clean when a layer gets its corrupted output
            attn_noise = torch.zeros(n_layers, dtype=torch.float64)
            mlp_noise = torch.zeros(n_layers, dtype=torch.float64)
            # Denoising: gain over corrupted when a layer gets its clean output
            attn_denoise = torch.zeros(n_layers, dtype=torch.float64)
            mlp_denoise = torch.zeros(n_layers, dtype=torch.float64)

            print(f"  -> Task: {task:<12} | Running resample patching (both directions)...", end="", flush=True)

            processed_samples = 0
            for clean_texts, corr_texts, labels in dataloader:
                if processed_samples >= MAX_SAMPLES:
                    break

                clean_tokens, corr_tokens = get_aligned_tokens(model, clean_texts, corr_texts, device)
                labels = labels.to(device)
                batch_len = len(clean_texts)

                with torch.no_grad():
                    # Clean and corrupted runs, caching layer outputs from both
                    clean_logits, clean_cache = model.run_with_cache(clean_tokens, names_filter=HOOK_FILTER)
                    corr_logits, corr_cache = model.run_with_cache(corr_tokens, names_filter=HOOK_FILTER)
                    base_clean_diff = logit_diff(clean_logits, labels).item()
                    base_corr_diff = logit_diff(corr_logits, labels).item()

                    total_clean_diff += base_clean_diff * batch_len
                    total_corr_diff += base_corr_diff * batch_len

                    for layer in range(n_layers):
                        attn_hook = f"blocks.{layer}.hook_attn_out"
                        mlp_hook = f"blocks.{layer}.hook_mlp_out"

                        # --- Noising: clean run, corrupted output at this layer ---
                        ld = logit_diff(model.run_with_hooks(
                            clean_tokens, fwd_hooks=[(attn_hook, partial(patch_hook, cached_activations=corr_cache))]
                        ), labels).item()
                        attn_noise[layer] += (base_clean_diff - ld) * batch_len

                        ld = logit_diff(model.run_with_hooks(
                            clean_tokens, fwd_hooks=[(mlp_hook, partial(patch_hook, cached_activations=corr_cache))]
                        ), labels).item()
                        mlp_noise[layer] += (base_clean_diff - ld) * batch_len

                        # --- Denoising: corrupted run, clean output at this layer ---
                        ld = logit_diff(model.run_with_hooks(
                            corr_tokens, fwd_hooks=[(attn_hook, partial(patch_hook, cached_activations=clean_cache))]
                        ), labels).item()
                        attn_denoise[layer] += (ld - base_corr_diff) * batch_len

                        ld = logit_diff(model.run_with_hooks(
                            corr_tokens, fwd_hooks=[(mlp_hook, partial(patch_hook, cached_activations=clean_cache))]
                        ), labels).item()
                        mlp_denoise[layer] += (ld - base_corr_diff) * batch_len

                del clean_cache, corr_cache
                processed_samples += batch_len

            print(f" Done ({processed_samples} samples)!")

            # Shared denominator: 1.0 = the full clean-vs-corrupted gap
            denom = total_clean_diff - total_corr_diff
            if abs(denom) < 1e-6:
                print(f"     [!] Clean and corrupted logit diffs are nearly equal for {task}; effects are unreliable.")
                denom = 1e-6

            df_effects = pd.DataFrame({
                "Layer": list(range(n_layers)),
                # Original column names kept so existing plots/tables still work (noising direction)
                "Attention_Causal_Effect": (attn_noise / denom).numpy(),
                "MLP_Causal_Effect": (mlp_noise / denom).numpy(),
                # New: denoising direction
                "Attention_Denoising_Effect": (attn_denoise / denom).numpy(),
                "MLP_Denoising_Effect": (mlp_denoise / denom).numpy(),
                "Mean_Clean_Logit_Diff": total_clean_diff / processed_samples,
                "Mean_Corrupted_Logit_Diff": total_corr_diff / processed_samples,
                "N_Samples": processed_samples,
            })
            df_effects.to_csv(out_csv, index=False)
            print(f"     [✓] Saved {out_csv}")

            # Two panels: necessity (noising) and sufficiency (denoising)
            layers_x = list(range(n_layers))
            fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
            panels = [
                (axes[0], df_effects["Attention_Causal_Effect"], df_effects["MLP_Causal_Effect"],
                 "Noising (clean run, corrupted layer patched in)", "Normalized drop\n(1.0 = full drop to corrupted)"),
                (axes[1], df_effects["Attention_Denoising_Effect"], df_effects["MLP_Denoising_Effect"],
                 "Denoising (corrupted run, clean layer patched in)", "Normalized recovery\n(1.0 = full recovery to clean)"),
            ]
            for ax, attn_vals, mlp_vals, title, ylabel in panels:
                ax.plot(layers_x, attn_vals, marker='o', label='Attention layer', color='#2d61b0', linewidth=2, alpha=0.9)
                ax.plot(layers_x, mlp_vals, marker='s', label='MLP layer', color='#bd3e3e', linewidth=2, alpha=0.9)
                ax.axhline(y=0.0, color='gray', linestyle='--', alpha=0.5)
                ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)
                ax.set_title(title, fontsize=11)
                ax.set_xlabel("Layer", fontsize=10)
                ax.set_ylabel(ylabel, fontsize=10)
                ax.grid(True, alpha=0.25)
                ax.legend(loc='upper right', fontsize=9)
            fig.suptitle(f"Layer-Wise Resample Patching | {model_slug} | Task: {task.upper()}", fontsize=12)
            fig.tight_layout()
            fig.savefig(out_png, dpi=300)
            plt.close('all')
            print(f"     [✓] Saved {out_png}")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    print("\n" + "="*70)
    print("ALL CAUSAL ACTIVATION PATCHING EXPERIMENTS COMPLETED")
    print("="*70)


if __name__ == "__main__":
    main()
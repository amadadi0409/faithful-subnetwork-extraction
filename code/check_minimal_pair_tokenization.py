"""
Checks whether the minimal-pair control prompts line up with the probability prompts for each tokenizer.
For every pair with the same numbers it compares the token count, where the two percentages start, and the answer token IDs.
The templates and numbers are imported from create_expanded_dataset.py and lexical_control_analysis.py so it tests exactly what the experiment uses.
It only loads tokenizers, so no GPU is needed.
Saves minimal_pair_tokenization_report.csv.
"""

import re
import pandas as pd
from transformers import AutoTokenizer
from config import MODELS, HF_TOKEN
from create_expanded_dataset import CANONICAL_TEMPLATES
from lexical_control_analysis import CONTROL_DOMAINS, SAMPLES_PER_DOMAIN, SEED, generate_domain_dataset, resolve_token_id

PCT_RE = re.compile(r"(\d+)%")


def token_index_of_char(offsets, char_idx):
    """Index of the first token whose span ends after char_idx."""
    for i, (start, end) in enumerate(offsets):
        if end > char_idx:
            return i
    return None


def number_token_positions(tokenizer, prompt):
    enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    positions = [token_index_of_char(enc["offset_mapping"], m.start(1)) for m in PCT_RE.finditer(prompt)]
    return len(enc["input_ids"]), positions


def main():
    rows = []
    for model_name in MODELS:
        slug = model_name.split("/")[-1]
        tok = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN, trust_remote_code=True)
        if not tok.is_fast:
            print(f"[!] {slug}: tokenizer is not a fast tokenizer, offsets unavailable. Skipping.")
            continue
        print(f"\n{'='*70}\n{slug}\n{'='*70}")

        for d_key, d_info in CONTROL_DOMAINS.items():
            control = generate_domain_dataset(tok, d_key, count=SAMPLES_PER_DOMAIN, seed=SEED)
            n = len_ok = pos_ok = ans_ok = 0
            example = None
            for s in control:
                pa, pb = [int(x) for x in PCT_RE.findall(s["clean"])]
                prob_prompt = CANONICAL_TEMPLATES["comparison"].format(pa=pa, pb=pb)

                len_p, pos_p = number_token_positions(tok, prob_prompt)
                len_c, pos_c = number_token_positions(tok, s["clean"])
                same_len = len_p == len_c
                same_pos = pos_p == pos_c
                same_ans = all(resolve_token_id(tok, prob_prompt, f" {a}") == resolve_token_id(tok, s["clean"], f" {a}")
                               for a in ("A", "B"))

                n += 1
                len_ok += same_len
                pos_ok += same_pos
                ans_ok += same_ans
                if example is None and not (same_len and same_pos):
                    example = (prob_prompt, len_p, pos_p, s["clean"], len_c, pos_c)

            rows.append({
                "Model": slug, "Domain": d_info["name"], "N_Pairs": n,
                "Pct_Same_Length": 100 * len_ok / n,
                "Pct_Same_Number_Positions": 100 * pos_ok / n,
                "Pct_Same_Answer_Token_Ids": 100 * ans_ok / n,
            })
            print(f"  {d_info['name']:<22} same length {100*len_ok/n:5.1f}% | same number positions "
                  f"{100*pos_ok/n:5.1f}% | same answer ids {100*ans_ok/n:5.1f}%")
            if example:
                p, lp, pp, c, lc, pc = example
                print(f"    e.g. probability: {lp} tokens, numbers at {pp}  | {p}")
                print(f"         control:     {lc} tokens, numbers at {pc}  | {c}")

    pd.DataFrame(rows).to_csv("minimal_pair_tokenization_report.csv", index=False)
    print("\nSaved minimal_pair_tokenization_report.csv")


if __name__ == "__main__":
    main()
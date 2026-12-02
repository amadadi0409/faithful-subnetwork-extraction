"""
Builds the discovery (50%), validation (25%) and test (25%) splits by splitting the underlying number configurations, so no clean prompt in val/test ever appears in discovery.
Comparison and Logic configs are unordered pairs, so a prompt and its swapped corrupted version always land in the same split.
Complement and Summation now use two-decimal values (0.ab), and their corruptions are drawn from the same split.
The paraphrase suite uses test-split numbers, and the numerical OOD suite uses numbers outside the training format (1-4%/96-99%, 3-digit integers, three-decimal values).
All randomness comes from seeded generators, the numbers are the same for every model, and the config-to-split assignment is saved to dataset_split_configs.csv.
"""

import csv
import random
import pandas as pd
from transformers import AutoTokenizer
from huggingface_hub import login
from config import MODELS, HF_TOKEN

SEED = 42

# Sample counts per task
N_DISC = 200        # 200 per task = 800 total pairs (Discovery)
N_VAL = 100         # 100 per task = 400 total pairs (Validation)
N_TEST_ID = 100     # 100 per task = 400 total pairs (Test ID)
N_PARA_PER_T = 100  # 100 per template * 3 templates * 4 tasks = 1200 total pairs
N_OOD = 100         # 100 per task = 400 total pairs (Numerical OOD)

SPLIT_FRACTIONS = [("discovery", 0.50), ("val", 0.25), ("test_id", 0.25)]
SPLIT_SIZES = {"discovery": N_DISC, "val": N_VAL, "test_id": N_TEST_ID}

# TEMPLATES. Complement/summation values are passed in as digit strings ("07", "123").
CANONICAL_TEMPLATES = {
    "comparison": "Event A has a {pa}% probability. Event B is the complement of A, with a {pb}% probability. The more likely event is Event",
    "logic": "Boolean expression: ({px} > {py}). Result:",
    "complement": "Using the complement rule: If P(A) = 0.{a}, then P(not A) = 1.0 - 0.{a} = 0.",
    "summation": "We sum the disjoint probabilities: 0.{a} + 0.{b} = 0.",
}

PARAPHRASE_TEMPLATES = {
    "comparison": [
        ("T1_structured", "Probability comparison: Event A = {pa}%, Event B = {pb}%. The more likely event is Event"),
        ("T2_qa_format", "Question: Which has higher probability, Event A ({pa}%) or Event B ({pb}%)?\nAnswer: Event"),
        ("T3_options", "Between Option A ({pa}% probability) and Option B ({pb}% probability), the more probable option is Option"),
    ],
    "logic": [
        ("T1_evaluates_to", "The boolean statement ({px} > {py}) evaluates to"),
        ("T2_inequality", "Mathematical inequality: {px} > {py}. Result:"),
        ("T3_code_style", "Boolean check: {px} > {py} ->"),
    ],
    "complement": [
        ("T1_math", "Calculate the complement probability: 1.0 - 0.{a} = 0."),
        ("T2_universe", "The total probability is 1.0. If Event X has chance 0.{a}, the remaining probability is 0."),
        ("T3_qa", "Question: If P(E) = 0.{a}, what is P(E')?\nAnswer: 0."),
    ],
    "summation": [
        ("T1_math", "Calculate the combined probability: 0.{a} + 0.{b} = 0."),
        ("T2_rule", "If events A and B are disjoint with probabilities 0.{a} and 0.{b}, then P(A or B) = 0."),
        ("T3_simple_sum", "Summing disjoint chances: 0.{a} + 0.{b} = 0."),
    ],
}


# 1. NUMBER CONFIGURATIONS (no tokenizer involved, so they are identical for every model)
# Values ending in 0 are excluded for decimals so "0.50" never competes with "0.5".
def comparison_configs():
    """Unordered (low, high) with low + high = 100; a prompt and its swap share a config."""
    return [(lo, 100 - lo) for lo in range(5, 41)]


def logic_configs():
    """Unordered (x, y), 5 <= x < y <= 95, at least 10 apart; a prompt and its swap share a config."""
    return [(x, y) for x in range(5, 96) for y in range(x + 10, 96)]


def complement_configs(digits=2):
    """Values a (as 0.a) whose complement also has no trailing zero."""
    top = 10 ** digits
    return [a for a in range(1, top) if a % 10 != 0]


def summation_configs(digits=2):
    """Unordered (a, b) with a + b < 1 as decimals, no trailing zeros, and a sum whose
    first decimal digit is nonzero (so the answer has the same number of digits)."""
    top = 10 ** digits
    return [(a, b) for a in range(1, top) for b in range(a, top)
            if a % 10 and b % 10 and a + b < top and (a + b) % 10 and (a + b) >= top // 10]


def first_digit(value, digits):
    return str(value).zfill(digits)[0]


def partition(configs, rng):
    """Shuffles configs and cuts them 50/25/25 into discovery/val/test."""
    configs = list(configs)
    rng.shuffle(configs)
    n = len(configs)
    cut1 = round(n * SPLIT_FRACTIONS[0][1])
    cut2 = cut1 + round(n * SPLIT_FRACTIONS[1][1])
    return {"discovery": configs[:cut1], "val": configs[cut1:cut2], "test_id": configs[cut2:]}


def draw_numbers(task, pool, rng, digits=2):
    """One clean/corrupted numeric example from a config pool. Corruptions come from the
    same pool and always change the first answer digit (the token being predicted)."""
    if task == "comparison":
        lo, hi = rng.choice(pool)
        pa, pb = (lo, hi) if rng.random() < 0.5 else (hi, lo)
        return {"pa": pa, "pb": pb}
    if task == "logic":
        x, y = rng.choice(pool)
        px, py = (x, y) if rng.random() < 0.5 else (y, x)
        return {"px": px, "py": py}
    top = 10 ** digits
    if task == "complement":
        a = rng.choice(pool)
        options = [f for f in pool if first_digit(top - f, digits) != first_digit(top - a, digits)]
        return {"a": a, "fake_a": rng.choice(options), "digits": digits}
    if task == "summation":
        a, b = rng.choice(pool)
        if rng.random() < 0.5:
            a, b = b, a
        options = [p for p in pool if first_digit(p[0] + p[1], digits) != first_digit(a + b, digits)]
        fa, fb = rng.choice(options)
        if rng.random() < 0.5:
            fa, fb = fb, fa
        return {"a": a, "b": b, "fake_a": fa, "fake_b": fb, "digits": digits}
    raise ValueError(task)


# 2. PROMPTS (tokenizer only used to look up the answer token ids)
class DatasetBuilder:
    def __init__(self, model_name):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN, trust_remote_code=True)

    def resolve_token_id(self, prompt, answer_text):
        """Resolves target next-token ID in-context to avoid token boundary artifacts."""
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        full_ids = self.tokenizer.encode(prompt + answer_text, add_special_tokens=False)
        if len(full_ids) > len(prompt_ids):
            return full_ids[len(prompt_ids)]
        return self.tokenizer.encode(answer_text, add_special_tokens=False)[-1]

    def build(self, task, template, nums):
        if task == "comparison":
            pa, pb = nums["pa"], nums["pb"]
            clean, corrupted = template.format(pa=pa, pb=pb), template.format(pa=pb, pb=pa)
            correct, incorrect = (" A", " B") if pa > pb else (" B", " A")
        elif task == "logic":
            px, py = nums["px"], nums["py"]
            clean, corrupted = template.format(px=px, py=py), template.format(px=py, py=px)
            correct, incorrect = (" True", " False") if px > py else (" False", " True")
        elif task == "complement":
            d, top = nums["digits"], 10 ** nums["digits"]
            clean = template.format(a=str(nums["a"]).zfill(d))
            corrupted = template.format(a=str(nums["fake_a"]).zfill(d))
            correct, incorrect = str(top - nums["a"]).zfill(d), str(top - nums["fake_a"]).zfill(d)
        elif task == "summation":
            d = nums["digits"]
            clean = template.format(a=str(nums["a"]).zfill(d), b=str(nums["b"]).zfill(d))
            corrupted = template.format(a=str(nums["fake_a"]).zfill(d), b=str(nums["fake_b"]).zfill(d))
            correct = str(nums["a"] + nums["b"]).zfill(d)
            incorrect = str(nums["fake_a"] + nums["fake_b"]).zfill(d)
        else:
            raise ValueError(task)

        c_id = self.resolve_token_id(clean, correct)
        i_id = self.resolve_token_id(clean, incorrect)
        if c_id == i_id:
            raise ValueError(f"[{self.model_name}] correct and incorrect answers share a token id: {clean!r}")
        if len(self.tokenizer.encode(clean)) != len(self.tokenizer.encode(corrupted)):
            raise ValueError(f"[{self.model_name}] clean and corrupted differ in length: {clean!r} vs {corrupted!r}")
        return {"clean": clean, "corrupted": corrupted, "correct_idx": c_id, "incorrect_idx": i_id, "task": task}


# 3. NUMBERS FOR EVERY SUITE (seeded, independent of the tokenizer)
TASKS = ["comparison", "logic", "complement", "summation"]
CONFIG_FNS = {"comparison": comparison_configs, "logic": logic_configs,
              "complement": complement_configs, "summation": summation_configs}


def generate_all_numbers():
    rng = random.Random(SEED)
    pools = {task: partition(CONFIG_FNS[task](), rng) for task in TASKS}

    splits = {s: [] for s in SPLIT_SIZES}
    for task in TASKS:
        for split, n in SPLIT_SIZES.items():
            splits[split] += [(task, CANONICAL_TEMPLATES[task], None, draw_numbers(task, pools[task][split], rng))
                              for _ in range(n)]
    for split in splits:
        rng.shuffle(splits[split])

    # Paraphrases: new templates, numbers from the TEST split only
    para_rng = random.Random(SEED + 100)
    paraphrase = [(task, tmpl, t_id, draw_numbers(task, pools[task]["test_id"], para_rng))
                  for task in TASKS for t_id, tmpl in PARAPHRASE_TEMPLATES[task] for _ in range(N_PARA_PER_T)]

    # Numerical OOD: values outside anything used in discovery/val/test
    ood_rng = random.Random(SEED + 200)
    ood_pools = {
        "comparison": [(lo, 100 - lo) for lo in (1, 2, 3, 4)],
        "logic": None,
        "complement": complement_configs(digits=3),
        "summation": summation_configs(digits=3),
    }
    ood = []
    for _ in range(N_OOD):
        ood.append(("comparison", CANONICAL_TEMPLATES["comparison"], None,
                    draw_numbers("comparison", ood_pools["comparison"], ood_rng)))
    for _ in range(N_OOD):
        px = ood_rng.randint(100, 999)
        py = ood_rng.randint(100, 999)
        while abs(px - py) < 25:
            py = ood_rng.randint(100, 999)
        ood.append(("logic", CANONICAL_TEMPLATES["logic"], None, {"px": px, "py": py}))
    for task in ("complement", "summation"):
        for _ in range(N_OOD):
            ood.append((task, CANONICAL_TEMPLATES[task], None, draw_numbers(task, ood_pools[task], ood_rng, digits=3)))

    return pools, splits, paraphrase, ood


def save_split_csv(filepath, rows, extra_keys=()):
    keys = ["clean", "corrupted", "correct_idx", "incorrect_idx", "task", *extra_keys]
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  -> Saved {filepath:<50} ({len(rows):4d} pairs)")


def save_config_assignment(pools):
    rows = [{"task": task, "split": split, "config": str(cfg)}
            for task in TASKS for split, cfgs in pools[task].items() for cfg in cfgs]
    pd.DataFrame(rows).to_csv("dataset_split_configs.csv", index=False)
    print("  -> Saved dataset_split_configs.csv (which number configs went to which split)")


def main():
    login(token=HF_TOKEN)
    print("=" * 80)
    print("GENERATING CONFIG-DISJOINT SPLITS & GENERALIZATION SUITES")
    print("=" * 80)

    pools, splits, paraphrase, ood = generate_all_numbers()
    for task in TASKS:
        sizes = {s: len(c) for s, c in pools[task].items()}
        print(f"  {task:<11} configs per split: {sizes}")
    save_config_assignment(pools)

    for model_name in MODELS:
        slug = model_name.split("/")[-1]
        print(f"\nProcessing Tokenizer for: {model_name}")
        builder = DatasetBuilder(model_name)

        for split, items in splits.items():
            rows = [builder.build(task, tmpl, nums) for task, tmpl, _, nums in items]
            name = {"discovery": "discovery", "val": "val", "test_id": "test_id"}[split]
            save_split_csv(f"probability_{name}_{slug}.csv", rows)

        para_rows = []
        for task, tmpl, t_id, nums in paraphrase:
            r = builder.build(task, tmpl, nums)
            r["template_id"] = t_id
            para_rows.append(r)
        save_split_csv(f"probability_test_paraphrase_{slug}.csv", para_rows, extra_keys=("template_id",))

        ood_rows = [builder.build(task, tmpl, nums) for task, tmpl, _, nums in ood]
        save_split_csv(f"probability_test_num_ood_{slug}.csv", ood_rows)

    print("\n" + "=" * 80)
    print("ALL 5 DATASET SPLITS PER MODEL GENERATED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
import os

HF_TOKEN = os.environ.get("HF_TOKEN", "Blank")

MODELS = [
    "google/gemma-3-4b-pt",
    "google/gemma-3-12b-pt",
    "mistralai/Mistral-7B-v0.1",
    "Qwen/Qwen3-8B",
]

TASKS = ["comparison", "logic", "complement", "summation"]


# config.py - a shared configuration for the whole project
"""
    Keep the setting in one place so that training and inference always use the same model, prompt and sequence length.
"""

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0" # base model that get fine-tuned with LoRA
FEVER_ID = "maxzoech/fever"                     # HF dataset used for claim/evidence/label training data
MAX_LEN = 640                                   # max tokens per training example, it was set to 640 to prevent token getting cut off
SEED = 42                                       # Random seed, for a reproducible results

# system prompt telling the model its job, used for both training and evaluate
SYSTEM_PROMPT = ("You are a fact-cecker. Using only the evidence, give a one sentence statement rationale that quotes it, then a verdict.")
"""
train.py: LoRA fine-tuning of TinyLlama on the FEVER data built by data.py.

Output: LoRA adapter saved to outputs/lora (merge.py turns it into a standalone model).
"""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig


from config import MODEL_ID, MAX_LEN, SEED
from datasets import concatenate_datasets
from data import build_fever, build_isot

N_FEVER = 15000                 # FEVER training examples
N_ISOT = 5000                   # ISOT training examples (cleaned news articles, weak labels)
QUICK = "--quick" in sys.argv   # short smoke-test run
OUT_DIR = "outputs/lora"

# --- Tokenizer ---
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token

# --- Model, loaded in 4-bit to save GPU memory ---
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, 
    quantization_config=bnb, 
    device_map="auto",
    use_kernels=False,      # transformers 5 can try to download optimized "kernels" that need triton, which Windows lacks
)

# --- LoRA: train small adapter matrices instead of the whole model ---
lora = LoraConfig(
    r=16,                   # adapter size
    lora_alpha=32,          # scaling factor
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)


# --- Data ---
# build_fever and build_isot return prompt/completion are mixed together here
fever_tr, fever_va, _ = build_fever(n_train=N_FEVER, n_val=300)
isot_tr, isot_va = build_isot(n_train=N_ISOT, n_val=200)
cols = ["prompt", "completion"]
train_ds = concatenate_datasets([fever_tr.select_columns(cols), isot_tr.select_columns(cols)]).shuffle(seed=SEED)
val_ds = concatenate_datasets([fever_va.select_columns(cols), isot_va.select_columns(cols)]).shuffle(seed=SEED)

# SFTTrainer applies the chat template and computes loss on the completion only.
# --- Training settings ---
args = SFTConfig(
    output_dir=OUT_DIR,
    max_length=MAX_LEN,
    completion_only_loss=True,      # learn the answer, not the prompt
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=1,
    max_steps=20 if QUICK else -1,  # -1 = run the full epoch
    logging_steps=10,               #print the loss every 10steps
    eval_strategy="steps",
    eval_steps=200,                 #validation loss every 200steps
    save_strategy="epoch",
    bf16=True,
    gradient_checkpointing=True,    # saves memory at some cost in speed
    report_to="none",
    seed=SEED,
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    peft_config=lora,
    processing_class=tok,
)

trainer.train()
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print("Save adapter to", OUT_DIR)
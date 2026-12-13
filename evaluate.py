#
# evaluate.py: evaluates the fine-tuned verifier (base TinyLlama + LoRA adapter)
#   1. FEVER test claims (with evidence): accuracy and macro F1 over SUPPORTED / REFUTED / NOT ENOUGH INFO, 
#       plus a simple groundedness check on the rationales
#   2. Held-out ISOT articles in three versions (original, no_cues, no_style): accuracy and macro F1 over
#        SUPPORTED (= real) and REFUTED (= fake). The same articles are used for every version, so the drop 
#        from original to no_cues is directly comparable to the baseline's drop
import argparse
import json
import os
import re

import pandas as pd

from sklearn.metrics import accuracy_score, f1_score
from config import MODEL_ID, SEED

FEVER_LABELS = ["SUPPORTED", "REFUTED", "NOT ENOUGH INFO"]
ISOT_LABELS = ["SUPPORTED", "REFUTED"]

def parse_verdict(text):
    # Grab the verdict from model's output, return None if nothing
    m = re.search(r"Verdict:\s*(SUPPORTED|REFUTED|NOT ENOUGH INFO)", text)
    return m.group(1) if m else None

def normalize(s):
    return " ".join(s.lower().split())

def quote_check(output, evidence):
    """For a rationale of the form: The evidence states "...", which supports/contradicts the claim

    Returns:
        quote_found_in_evidence, verb_matches_verdict or (None, None) if there is no quote
    """
    # For a rationale of the form: The evidence states "...", which supports/contradicts the claim
    m = re.search(r'The evidence states "(.+?)", which (supports|contradicts) the claim', output, re.S)
    if not m:
        return None, None
    found = normalize(m.group(1)) in normalize(evidence)
    verdict = parse_verdict(output)
    verb_ok = (m.group(2) == "supports" and verdict == "SUPPORTED") or \
              (m.group(2) == "contradicts" and verdict == "REFUTED")
    return found, verb_ok

def score(y_true, y_pred, labels):
    """Getting accuracy and f1_score, no verdict means wrong"""
    pred = [p if p is not None else "NONE" for p in y_pred]
    return {
        "n": len(y_true),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "macro_f1": round(f1_score(y_true, pred, labels=labels, average="macro", zero_division=0), 4),
        "no_verdict_rate": round(sum(p is None for p in y_pred) / len(y_pred), 4),
        "not_enough_info_rate": round(sum(p == "NOT ENOUGH INFO" for p in y_pred) / len(y_pred), 4),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="outputs/lora", help="folder with the trained LoRA adapter")
    ap.add_argument("--fever-n", type=int, default=500, help="FEVER test examples")
    ap.add_argument("--isot-n", type=int, default=1000, help="held-out ISOT articles (balanced real/fake)")
    ap.add_argument("--tag", default="verifier", help="name used for the output files")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from data import build_fever, isot_example
    from isot import get_splits

    tok = AutoTokenizer.from_pretrained(args.adapter)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto", use_kernels=False)
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    @torch.no_grad()
    def generate(prompts, max_new=200):
        """prompts: list of chat-message lists. Returns the generated text for each (greedy decoding)."""
        outs = []
        for i in range(0, len(prompts), args.batch):
            texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts[i:i + args.batch]]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

            print(f"  {min(i + args.batch, len(prompts))}/{len(prompts)}", end="\r")
        print()
        return outs

    results, rows = {}, []

    # --- 1. FEVER (claims with evidence) ---
    print("FEVER test...")
    _, _, fever_test = build_fever(n_train=1, n_val=1, n_test=args.fever_n)
    prompts = [ex["prompt"] for ex in fever_test]
    truth = [ex["verdict"] for ex in fever_test]
    outs = generate(prompts)
    preds = [parse_verdict(o) for o in outs]
    results["fever"] = score(truth, preds, FEVER_LABELS)

    checks = [quote_check(o, ex["prompt"][1]["content"]) for o, ex in zip(outs, fever_test)]
    quoted = [c for c in checks if c[0] is not None]
    results["fever"]["rationales_with_quote"] = len(quoted)
    if quoted:
        results["fever"]["quote_found"] = round(sum(c[0] for c in quoted) / len(quoted), 4)
        results["fever"]["verb_agreement"] = round(sum(c[1] for c in quoted) / len(quoted), 4)
    rows += [{"set": "fever", "truth": t, "pred": p, "output": o} for t, p, o in zip(truth, preds, outs)]

    # --- 2. Held-out ISOT articles, three text versions, same articles each time ---
    print("ISOT test...")
    _, test = get_splits()
    half = args.isot_n // 2
    sample = test.groupby("label").sample(n=min(half, int(test["label"].value_counts().min())), random_state=SEED)
    for version in ["original", "no_cues", "no_style"]:
        exs = [isot_example(r, version) for _, r in sample.iterrows()]
        outs = generate([ex["prompt"] for ex in exs])
        truth = [ex["verdict"] for ex in exs]
        preds = [parse_verdict(o) for o in outs]
        results[f"isot_{version}"] = score(truth, preds, ISOT_LABELS)
        rows += [{"set": f"isot_{version}", "truth": t, "pred": p, "output": o} for t, p, o in zip(truth, preds, outs)]

    # The drop that the proposal compares against the baseline
    for v in ["no_cues", "no_style"]:
        results[f"isot_accuracy_drop_original_to_{v}"] = round(
            results["isot_original"]["accuracy"] - results[f"isot_{v}"]["accuracy"], 4)

    # --- Save and print ---
    os.makedirs("results", exist_ok=True)
    with open(f"results/eval_{args.tag}.json", "w") as f:
        json.dump(results, f, indent=2)
    pd.DataFrame(rows).to_csv(f"results/eval_{args.tag}_predictions.csv", index=False)

    print("\n" + json.dumps(results, indent=2))
    if os.path.exists("results/baseline_final.json"):
        print("\nBaseline (full ISOT test set) for comparison:")
        print(json.dumps(json.load(open("results/baseline_final.json")), indent=2))
    print(f"\nSaved results/eval_{args.tag}.json and results/eval_{args.tag}_predictions.csv")


if __name__ == "__main__":
    main()
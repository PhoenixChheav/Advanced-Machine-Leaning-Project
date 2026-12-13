"""
data.py: turns raw datasets into the format the model trains on. Training examples are built from two sources:
  - FEVER: claims + Wikipedia evidence + a three-way label (build_fever)
  - ISOT:  news articles, cleaned of source cues by isot.py, with a weak
           claim label taken from the article label (build_isot)

FEVER (claims with Wikipedia evidence):
    claim = the FEVER claim, evidence = the 3 evidence sentences that overlap the claim most,
    rationale = a template that quotes the best sentence.

ISOT (news articles):
    claim = the article headline, evidence = the first ISOT_LEAD_WORDS (150) words of the article body,
    rationale = one fixed sentence (no external evidence exists), verdict from the article label
    (real -> SUPPORTED, fake -> REFUTED).
"""
import re
from datasets import load_dataset
from config import FEVER_ID, SEED, SYSTEM_PROMPT

VERDICT = {"SUPPORTS": "SUPPORTED", "REFUTES": "REFUTED", "NOT ENOUGH INFO" : "NOT ENOUGH INFO"}
TOKENS = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]", "-LCB-": "{", "-RCB-": "}",}

def clean(text):
    # Make FEVER evidence readable: replace -LRB- etc. and fix odd spacing
    for k, v in TOKENS.items():
        text = text.replace(k, v)
    text = re.sub(r"\s+([.,;:!?)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)

    return re.sub(r"\s+", " ", text).strip()

def words(s):
    # Lowercased set of words in a string; used to compare a claim with a sentence
    return set(re.findall(r"\w+", s.lower()))

def pick_sentences(claim, raw_evidence, k=3):
    """
    FEVER evidence is one long string of many sentences, most of them only loosely related to the claim. 
    This keeps the k sentences that share the most words with the claim (a cheap relevance score)

    Returns:
        - the kept sentences (cleaned, in their original order), used as the evidence in the prompt
        - the single best sentence (capped at 250 chars), used as the quote in the rationale
    """
    sents = [s.strip() for s in re.split(r"(?<= \.)\s+", raw_evidence) if len(s.strip()) > 20]
    if not sents:
        return [], ""
    cw = words(claim)
    ranked = sorted(range(len(sents)), key=lambda i: -len(cw & words(sents[i])))
    keep = sorted(ranked[:k])
    return [clean(sents[i]) for i in keep], clean(sents[ranked[0]])[:250]

def mk_rationale(label, quote):
    """
    FEVER has no human-written explanations, so this builds a templated one.
    SUPPORTS/REFUTES quote the best evidence sentence; NOT ENOUGH INFO has
    nothing relevant to quote, so it gets a fixed sentence.
    """
    if label == "NOT ENOUGH INFO" or not quote:
        return "The evidence does not contain enough information to confirm or contradict the claim"

    verb = "supports" if label == "SUPPORTS" else "contradicts"
    return f'The evidence states "{quote}", which {verb} the claim.'

def build_prompt(claim, evidence_sents):
    """
    The input the model sees, as chat messages (system + user)
    Used for BOTH training and inference, so the prompts always match.
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f'Claim: {claim}\nEvidence: {" ".join(evidence_sents)}'},
    ]

def to_example(ex):
    """
    Converts raw FEVER row into a training example with three fields:
      prompt     - what the model reads (system prompt + claim + evidence)
      completion - what the model should answer (rationale + verdict)
      verdict    - just the verdict word, kept so evaluate.py can score accuracy
    SFTTrainer sees prompt/completion and computes loss only on the completion
    """
    sents, quote = pick_sentences(ex["claim"], ex["evidence"])
    verdict = VERDICT[ex["label"]]
    answer = f"Rationale: {mk_rationale(ex['label'], quote)}\nVerdict: {verdict}"
    return {
        "prompt": build_prompt(ex["claim"], sents),
        "completion": [{"role": "assistant", "content": answer}],
        "verdict": verdict,
    }

def build_fever(n_train=20000, n_val=1000, n_test=2000, seed=SEED):
    """Loads FEVER and returns (train, validation, test) in the format above.
    FEVER has no validation split, so one is carved out of train.The sizes are subsamples to keep the first training run fast,
    raise n_train once the pipeline works end to end.
    """
    ds = load_dataset(FEVER_ID, "default")
    cols = ds["train"].column_names
    train = ds["train"].shuffle(seed=seed)
    val = train.select(range(n_val)).map(to_example, remove_columns=cols)
    tr = train.select(range(n_val, n_val + n_train)).map(to_example, remove_columns=cols)
    te = ds["test"].shuffle(seed=seed).select(range(n_test)).map(to_example, remove_columns=cols)

    return tr, val, te

# ---------------------------------------------------------------------------
# ISOT examples (news articles, weak claim labels)
# ---------------------------------------------------------------------------
ISOT_RATIONALE = "No external evidence was retrieved, so this verdict rests only on the article text provided."
ISOT_LEAD_WORDS = 150

def isot_example(row, version="no_cues"):
    # turn the row into the same prompt/completion format as the FEVER examples
    title, _, body = row[version].partition("\n\n")
    lead = " ".join(body.split()[:ISOT_LEAD_WORDS])
    verdict = "REFUTED" if row["label"] == 1 else "SUPPORTED"
    return {
        "prompt": build_prompt(title.strip(), [lead]),
        "completion": [{"role": "assistant", "content": f"Rationale: {ISOT_RATIONALE}\nVerdict: {verdict}"}],
        "verdict": verdict,
    }

def build_isot(n_train=5000, n_val=200, seed=SEED, version="no_cues"):
    from datasets import Dataset
    from isot import get_splits

    # Only the TRAIN split is used here; the held-out test articles stay untouched for evaluate.py and baseline.py.
    # version="no_cues" means the verifier is trained on cue-removed text.
    train, _ = get_splits()
    shuffled = train.sample(frac=1, random_state=seed)

    # validation = n_val/2 articles per class; training = n_train/2 per class from the remaining rows (balanced real/fake)
    val = shuffled.groupby("label").head(n_val // 2)
    rest = shuffled.drop(val.index)
    tr = rest.groupby("label").head(n_train // 2)
    to_ds = lambda d:Dataset.from_list([isot_example(r, version) for _, r in d.iterrows()])
    return to_ds(tr), to_ds(val)

# prints the label balance, a few FEVER examples, token lengths (to check MAX_LEN) and one ISOT example
if __name__ == "__main__":
    from collections import Counter
    import numpy as np
    from transformers import AutoTokenizer
    from config import MODEL_ID

    tr, va, te = build_fever(n_train=2000, n_val=200, n_test=200)
    print(Counter(tr["verdict"]))
    for i in (0, 1, 2):
        print(tr[i]["prompt"][1]["content"], "\n->", tr[i]["completion"][0]["content"], "\n")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    lens = [len(tok(tok.apply_chat_template(e["prompt"] + e["completion"], tokenize=False)).input_ids) for e in tr]
    print("token length p50/p95/max:", np.percentile(lens, [50, 95, 100]))

    itr, iva = build_isot(n_train=200, n_val=20)
    print(Counter(itr["verdict"]))
    print(itr[0]["prompt"][1]["content"][:400], "\n->", itr[0]["completion"][0]["content"])
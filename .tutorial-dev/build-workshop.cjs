const fs = require('fs');
const files = {};
files['requirements.txt'] = `# Python 3.11; Linux/WSL2; one NVIDIA CUDA GPU.
# Use a torch 2.8.0 CUDA wheel compatible with your installed driver.
torch==2.8.0
transformers==4.56.2
peft==0.17.1
accelerate==1.10.1
bitsandbytes==0.47.0
datasets==4.1.1
huggingface-hub==0.34.4
scikit-learn==1.7.1
numpy==2.2.6
safetensors==0.6.2
`;
files['common.py'] = String.raw`"""Weights & Wisdom. Copyright 2026 Rajarshi Ray; rajarshir@gmail.com.
Data: BANKING77, PolyAI, CC BY 4.0; cite Casanueva et al. (2020).
Base: Qwen/Qwen2.5-0.5B-Instruct (Apache 2.0).
"""
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from sklearn.metrics import accuracy_score, f1_score, classification_report

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LABELS = ["card_arrival", "card_not_working", "cash_withdrawal_amount",
          "change_pin", "lost_or_stolen_card"]
SYSTEM = "Classify the banking request. Return exactly one label and no other text. Labels: " + ", ".join(LABELS)
MAX_LENGTH = 512

def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")

def messages(text, system=SYSTEM):
    return [{"role": "system", "content": system}, {"role": "user", "content": text}]

def load_base(model_id, revision, tokenizer_dir=None, compute_dtype=None):
    if not torch.cuda.is_available():
        raise RuntimeError("This QLoRA recipe needs a working NVIDIA CUDA GPU.")
    dtype = (getattr(torch, compute_dtype) if compute_dtype else
             torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Saved run used BF16. Use a BF16-capable GPU for matching evaluation.")
    tokenizer = (AutoTokenizer.from_pretrained(tokenizer_dir) if tokenizer_dir else
                 AutoTokenizer.from_pretrained(model_id, revision=revision))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, quantization_config=quant,
        device_map={"": 0}, torch_dtype=dtype, attn_implementation="sdpa")
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer, dtype

def encode(row, tokenizer):
    prompt = tokenizer.apply_chat_template(messages(row["text"]), tokenize=True,
                                            add_generation_prompt=True)
    full = tokenizer.apply_chat_template(
        messages(row["text"]) + [{"role": "assistant", "content": row["category"]}],
        tokenize=True, add_generation_prompt=False)
    if full[:len(prompt)] != prompt:
        raise ValueError("Chat template prompt is not a prefix. Inspect tokenization.")
    if len(full) > MAX_LENGTH:
        raise ValueError("Example exceeds 512 tokens; inspect it rather than truncating the target.")
    labels = [-100] * len(prompt) + full[len(prompt):]
    assert any(x != -100 for x in labels), "No supervised answer tokens"
    return {"input_ids": full, "attention_mask": [1] * len(full), "labels": labels}

class AnswerCollator:
    """Right-pad inputs and mask padding; preserve answer-only labels."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        labels = [f["labels"] for f in features]
        batch = self.tokenizer.pad(
            [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]}
             for f in features], padding=True, return_tensors="pt")
        length = batch["input_ids"].shape[1]
        batch["labels"] = torch.tensor([x + [-100] * (length-len(x)) for x in labels],
                                       dtype=torch.long)
        return batch

@torch.inference_mode()
def predict(model, tokenizer, text, system=SYSTEM):
    model.eval()
    prompt = tokenizer.apply_chat_template(messages(text, system), tokenize=False,
                                            add_generation_prompt=True)
    batch = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    if batch["input_ids"].shape[1] > MAX_LENGTH - 32:
        raise ValueError("Request too long for this workshop's inference policy.")
    ids = model.generate(**batch, max_new_tokens=32, do_sample=False, use_cache=True,
                         pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    raw = tokenizer.decode(ids[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return (raw if raw in LABELS else "__invalid__"), raw

def evaluate(model, tokenizer, rows, system=SYSTEM):
    predictions = []
    for i, row in enumerate(rows):
        label, raw = predict(model, tokenizer, row["text"], system)
        predictions.append({"text": row["text"], "gold": row["category"],
                            "predicted": label, "raw": raw})
        if (i+1) % 25 == 0:
            print(f"Evaluated {i+1}/{len(rows)}", flush=True)
    gold = [x["gold"] for x in predictions]
    pred = [x["predicted"] for x in predictions]
    report = {
        "n": len(rows), "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0),
        "invalid_rate": sum(x == "__invalid__" for x in pred) / len(pred),
        "per_class": classification_report(gold, pred, labels=LABELS,
                                            output_dict=True, zero_division=0)}
    return report, predictions
`;
files['train.py'] = String.raw`"""python train.py --smoke --out smoke-run
Then: python train.py --out banking-adapter
Copyright 2026 Rajarshi Ray; rajarshir@gmail.com.
"""
import argparse
import csv
import hashlib
import io
import json
import platform
import re
import urllib.request
from collections import Counter
from pathlib import Path
from importlib.metadata import version
import torch
from datasets import Dataset
from huggingface_hub import HfApi
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.model_selection import train_test_split
from transformers import Trainer, TrainingArguments, set_seed
from common import (MODEL, LABELS, SYSTEM, MAX_LENGTH, AnswerCollator, encode,
                    evaluate, load_base, write_json)

def download(url):
    req = urllib.request.Request(url, headers={"User-Agent": "WeightsAndWisdom-Workshop"})
    with urllib.request.urlopen(req, timeout=60) as response:
        return response.read()

def key(text):
    return re.sub(r"\s+", " ", text).strip().casefold()

def unique(rows):
    seen = {}
    for row in rows:
        if row["category"] not in LABELS:
            continue
        k = key(row["text"])
        if not k:
            raise ValueError("Empty query")
        if k in seen and seen[k]["category"] != row["category"]:
            raise ValueError(f"Conflicting labels for duplicate text: {k!r}")
        seen.setdefault(k, row)
    return list(seen.values())

def prepare(out, data_revision):
    repo = "PolyAI-LDN/task-specific-datasets"
    if not data_revision:
        data_revision = json.loads(download(f"https://api.github.com/repos/{repo}/commits/master"))["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", data_revision):
        raise ValueError("Use a full 40-character data commit SHA.")
    raw, hashes = {}, {}
    for split in ("train", "test"):
        blob = download(f"https://raw.githubusercontent.com/{repo}/{data_revision}/banking_data/{split}.csv")
        (out / f"source-{split}.csv").write_bytes(blob)
        hashes[split] = hashlib.sha256(blob).hexdigest()
        raw[split] = unique(list(csv.DictReader(io.StringIO(blob.decode("utf-8-sig")))))
    test_lookup = {key(r["text"]): r["category"] for r in raw["test"]}
    for row in raw["train"]:
        k = key(row["text"])
        if k in test_lookup and test_lookup[k] != row["category"]:
            raise ValueError("Train/test duplicate has conflicting labels; inspect source data.")
    clean = [r for r in raw["train"] if key(r["text"]) not in test_lookup]
    train, valid = train_test_split(clean, test_size=.15, random_state=42,
                                    stratify=[r["category"] for r in clean])
    splits = {"train": train, "validation": valid, "test": raw["test"]}
    for name, rows in splits.items():
        print(name, len(rows), dict(Counter(r["category"] for r in rows)))
    assert not ({key(r["text"]) for r in train} & {key(r["text"]) for r in valid})
    write_json(out / "splits.json", splits)
    return splits, data_revision, hashes

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="banking-adapter")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data-revision", help="Optional full GitHub commit SHA from a previous run.json")
    parser.add_argument("--model-revision", help="Optional model revision from a previous run.json")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Fix the GPU environment before downloading data.")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output folder is nonempty. Choose a fresh --out to preserve earlier runs.")
    out.mkdir(parents=True, exist_ok=True)
    set_seed(42)
    splits, data_sha, hashes = prepare(out, args.data_revision)
    model_sha = HfApi().model_info(MODEL, revision=args.model_revision or "main").sha
    model, tokenizer, dtype = load_base(MODEL, model_sha)
    train_rows = splits["train"][:16] if args.smoke else splits["train"]
    valid_rows = splits["validation"][:5] if args.smoke else splits["validation"]
    run = {"model": MODEL, "model_revision": model_sha, "data_revision": data_sha,
           "data_sha256": hashes, "labels": LABELS, "system": SYSTEM,
           "smoke": args.smoke, "max_length": MAX_LENGTH, "seed": 42,
           "compute_dtype": str(dtype).split(".")[-1],
           "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
           "versions": {p: version(p) for p in ["torch", "transformers", "peft", "datasets",
                                                "accelerate", "bitsandbytes", "huggingface-hub"]},
           "dataset_attribution": "BANKING77, PolyAI; Casanueva et al. 2020; CC BY 4.0"}
    write_json(out / "run.json", run)
    baseline, predictions = evaluate(model, tokenizer, valid_rows)
    write_json(out / "base-validation.json", {"metrics": baseline, "predictions": predictions})
    print("Base validation:", baseline["accuracy"], baseline["macro_f1"])
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=.05, bias="none",
                        task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable > 0, "Adapter not injected"
    train_data = Dataset.from_list([encode(row, tokenizer) for row in train_rows])
    valid_data = Dataset.from_list([encode(row, tokenizer) for row in valid_rows])
    first = train_data[0]
    print("First supervised text:", tokenizer.decode([x for x in first["labels"] if x != -100]))
    training_args = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=3,
        max_steps=2 if args.smoke else -1,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=2e-4,
        warmup_ratio=.1, lr_scheduler_type="cosine", optim="adamw_torch",
        bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
        gradient_checkpointing=True, max_grad_norm=1.0,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, logging_steps=1 if args.smoke else 10,
        report_to="none", seed=42, data_seed=42, label_names=["labels"])
    trainer = Trainer(model=model, args=training_args, processing_class=tokenizer,
                      train_dataset=train_data, eval_dataset=valid_data,
                      data_collator=AnswerCollator(tokenizer))
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak = torch.cuda.max_memory_allocated() / 1e9
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    adapted, predictions = evaluate(model, tokenizer, valid_rows)
    write_json(out / "adapter-validation.json", {"metrics": adapted, "predictions": predictions})
    run.update({"trainable_parameters": trainable, "peak_allocated_gb": peak,
                "best_checkpoint": trainer.state.best_model_checkpoint})
    write_json(out / "run.json", run)
    print("Adapter validation:", adapted["accuracy"], adapted["macro_f1"])
    print(f"Saved adapter to {out}. Peak allocated GPU memory: {peak:.2f} GB")
    if args.smoke:
        print("SMOKE TEST ONLY: two optimizer updates do not establish model quality.")
    else:
        print(f"When development is finished: python evaluate.py --adapter {out}")

if __name__ == "__main__":
    main()
`;
files['evaluate.py'] = String.raw`"""Fresh-process reload and final base-vs-adapter evaluation.
Copyright 2026 Rajarshi Ray; rajarshir@gmail.com.
"""
import argparse
import json
from pathlib import Path
from peft import PeftModel
from common import LABELS, evaluate, load_base, predict, write_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="banking-adapter")
    parser.add_argument("--text", help="Run a single request instead of the reserved test set")
    args = parser.parse_args()
    folder = Path(args.adapter)
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if run["labels"] != LABELS:
        raise ValueError("Label contract differs. Restore the matching common.py.")
    if run["smoke"] and not args.text:
        raise ValueError("Do not score the final test set on a smoke run. Complete a full run first.")
    model, tokenizer, _ = load_base(run["model"], run["model_revision"],
                                     tokenizer_dir=folder, compute_dtype=run["compute_dtype"])
    if args.text:
        model = PeftModel.from_pretrained(model, folder, is_trainable=False)
        label, raw = predict(model, tokenizer, args.text, run["system"])
        print(json.dumps({"label": label, "raw": raw}, indent=2))
        return
    rows = json.loads((folder / "splits.json").read_text(encoding="utf-8"))["test"]
    base_report, base_predictions = evaluate(model, tokenizer, rows, run["system"])
    model = PeftModel.from_pretrained(model, folder, is_trainable=False)
    adapter_report, adapter_predictions = evaluate(model, tokenizer, rows, run["system"])
    result = {"base": base_report, "adapter": adapter_report,
              "delta_accuracy": adapter_report["accuracy"] - base_report["accuracy"],
              "delta_macro_f1": adapter_report["macro_f1"] - base_report["macro_f1"],
              "base_predictions": base_predictions, "adapter_predictions": adapter_predictions}
    write_json(folder / "test-results.json", result)
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("predictions")}, indent=2))
    print("Saved test-results.json. Do not repeatedly tune on this test set.")

if __name__ == "__main__":
    main()
`;
files['xray.py'] = fs.readFileSync('.tutorial-dev/xray.py','utf8');
let html=fs.readFileSync('index.html','utf8');
const tag='<script id="workshop-data">window.WORKSHOP='+JSON.stringify(files).replace(/</g,'\\u003c')+';</script>';
html=html.replace(/<script id="workshop-data">[\s\S]*?<\/script>|<!-- WORKSHOP_DATA -->/,tag);
fs.writeFileSync('index.html',html);
for(const [,src] of html.matchAll(/<script(?: [^>]*)?>([\s\S]*?)<\/script>/g))new Function(src);
console.log('Embedded '+Object.keys(files).length+' files; JavaScript syntax valid; '+Buffer.byteLength(html)+' bytes.');

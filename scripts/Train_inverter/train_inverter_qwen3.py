"""Train a single-layer SIP inverter from local safetensors and the two bundled CSVs."""

import argparse
import csv
import hashlib
from importlib import import_module
import json
import math
import os
from pathlib import Path
import random
import runpy
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from PairLens.InversionModel.gru_inverter import GRUInverter

QWEN3 = ("Qwen3-8B", "Qwen3-14B", "Qwen3-32B")
QWEN25 = ("Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct", "Qwen2.5-32B-Instruct")
LLAMA = "Meta-Llama-3-8B-Instruct"
DEEPSEEK = "DeepSeek-V3.1"
GLM = "GLM-4.7"


def read_examples(tokenizer, cnn_csv, codealpaca_csv):
    rows = []
    with cnn_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            rows.append((f"cnn_{int(row['id']):06d}", row["text"]))
    digest = hashlib.sha256()
    with codealpaca_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            text = row["text"]
            if not text.startswith("### Question: ") or text.count("\n### Answer: ") != 1:
                raise ValueError(f"Ambiguous CodeAlpaca dialogue at row {row['id']}")
            prompt, completion = text.removeprefix("### Question: ").split("\n### Answer: ", 1)
            messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}]
            ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                                add_generation_prompt=False)
            index = int(row["id"])
            rows.append((f"codealpaca_{index:06d}", ids))
            digest.update(json.dumps([index, ids]).encode() + b"\n")
    return rows, digest.hexdigest()


def split_examples(rows, seed):
    # Preserve the two permutations used by pandas.sample and Dataset.train_test_split.
    shuffled = [rows[i] for i in np.random.RandomState(seed).permutation(len(rows))]
    order = np.random.default_rng(seed).permutation(len(rows))
    n_eval = math.ceil(len(rows) * 0.1)
    return ([shuffled[i] for i in order[n_eval:]], [shuffled[i] for i in order[:n_eval]])


def make_collator(tokenizer):
    def collate(rows):
        plain = [text for _, text in rows if isinstance(text, str)]
        cnn_ids = iter(tokenizer(plain, truncation=False)["input_ids"] if plain else [])
        ids = [next(cnn_ids) if isinstance(value, str) else value for _, value in rows]
        return tokenizer.pad({"input_ids": ids}, padding=True, return_attention_mask=True, return_tensors="pt")

    return collate


def load_encoder(name, model_path, dtype, device):
    if name in (LLAMA, GLM):
        filename = "llama3_bottom_originalpy" if name == LLAMA else "glm47_bottom_original copy.py"
        load_bottom = runpy.run_path(str(PROJECT_DIR / "PairLens/BottomModel" / filename))["load_bottom"]
    else:
        modules = dict.fromkeys(QWEN3, "qwen3_bottom_original")
        modules.update(dict.fromkeys(QWEN25, "qwen25_bottom_original"))
        modules[DEEPSEEK] = "deepseekv31_bottom_original"
        load_bottom = import_module(f"PairLens.BottomModel.{modules[name]}").load_bottom
    return load_bottom(model_path, dtype=dtype, device=device)


@torch.no_grad()
def evaluate(encoder, inverter, batches, tokenizer, device, chunk_size):
    from rouge import Rouge

    rouge = Rouge(metrics=["rouge-l"], stats=["f"])
    inverter.eval()
    loss_sum = rouge_sum = 0.0
    tokens = examples = 0

    def decode(row, length):
        return " ".join(tokenizer.decode(token, skip_special_tokens=True) for token in row[:length]) + " "

    for batch in batches:
        ids, mask = batch["input_ids"].to(device), batch["attention_mask"].to(device)
        hidden = encoder(ids, mask).float()
        loss, predicted = inverter.token_loss(hidden, ids, mask, chunk_size, return_predictions=True)
        lengths = batch["attention_mask"].sum(dim=1).tolist()
        pred = [decode(row, n) for row, n in zip(predicted.tolist(), lengths)]
        ref = [decode(row, n) for row, n in zip(batch["input_ids"].tolist(), lengths)]
        try:
            score = rouge.get_scores(pred, ref, avg=True, ignore_empty=True)["rouge-l"]["f"]
        except ValueError:
            score = 0.0
        loss_sum += loss.item() * sum(lengths)
        tokens += sum(lengths)
        rouge_sum += score * len(lengths)
        examples += len(lengths)
    inverter.train()
    return loss_sum / tokens, rouge_sum / examples


def save_checkpoint(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def train(args, device):
    from tqdm import tqdm
    from transformers import AutoTokenizer

    torch.set_num_threads(8)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f).exists() for f in ("run_config.json", "best_GRU_attacker.pt", "last_GRU_attacker.pt", "train_loss.csv")):
        raise FileExistsError(f"Training output already exists in {output}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    rows, chat_digest = read_examples(tokenizer, args.cnn_csv, args.codealpaca_csv)
    train_rows, eval_rows = split_examples(rows, args.seed)
    collate = make_collator(tokenizer)
    train_loader = DataLoader(train_rows, batch_size=args.micro_batch_size, shuffle=True, collate_fn=collate,
                              generator=torch.Generator().manual_seed(args.seed), pin_memory=True)
    eval_loader = DataLoader(eval_rows, batch_size=args.eval_batch_size, collate_fn=collate, pin_memory=True)
    dtype = torch.bfloat16 if args.model in (DEEPSEEK, GLM) else torch.float32
    encoder = load_encoder(args.model, args.model_path, dtype, device)
    width = encoder.config.hidden_size
    inverter = GRUInverter(vocab_size=len(tokenizer), input_dim=width).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(inverter.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay, foreach=False)
    total = args.epochs * len(train_loader)
    accumulation = args.gradient_accumulation_steps
    template = tokenizer.get_chat_template()
    chat_info = dict(template_sha256=hashlib.sha256(template.encode()).hexdigest(),
                     token_ids_sha256=chat_digest, roles=["user", "assistant"], add_generation_prompt=False,
                     system_prompt="tokenizer default", truncation=False, split="test",
                     rows=sum(isinstance(value, list) for _, value in rows))
    config = dict(vars(args), input_dim=width, vocab_size=len(tokenizer), bottom_num_layers=1,
                  precision="bf16" if dtype == torch.bfloat16 else "fp32", attacker_precision="fp32",
                  gru_hidden_size=4096, dropout=inverter.dropout_rt, output_before_final_norm=True,
                  effective_batch_size=args.micro_batch_size * accumulation, accumulate_across_epochs=True,
                  total_microsteps=total, train_examples=len(train_rows), eval_examples=len(eval_rows),
                  attn_implementation=encoder.config._attn_implementation, codealpaca_chat=chat_info,
                  codealpaca_native_chat=True, model_type=encoder.config.model_type, top_k=0,
                  mode="dense_first_layer", fit_target="unshifted_tokens_without_padding")
    config = json.loads(json.dumps(config, default=str))
    with (output / "run_config.json").open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
    write_json(output / "data_split.json", {"train": [r[0] for r in train_rows], "test": [r[0] for r in eval_rows]})
    (output / "chat_template.jinja").write_text(template, encoding="utf-8")
    write_json(output / "encoder_load_audit.json", encoder.load_audit)
    best = -math.inf
    step = updates = window_tokens = 0

    def snapshot(epoch):
        return dict(attack_model_state_dict=inverter.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                    best_rouge_l_f=best, global_step=step, optimizer_step=updates, epoch=epoch,
                    gradient_accumulation_steps=accumulation, micro_batch_size=args.micro_batch_size,
                    effective_batch_size=config["effective_batch_size"], bottom_num_layers=1, input_dim=width,
                    gru_hidden_size=4096, vocab_size=len(tokenizer), output_before_final_norm=True,
                    top_k=0, mode="dense_first_layer", run_config=config)

    with (output / "train_loss.csv").open("w", newline="") as train_log, \
         (output / "eval_loss_rouge_l_f.csv").open("w", newline="") as eval_log, \
         tqdm(total=total, desc=args.model) as progress:
        train_csv, eval_csv = csv.writer(train_log), csv.writer(eval_log)
        train_csv.writerow(["global_step", "loss", "epoch", "optimizer_step"])
        eval_csv.writerow(["global_step", "loss", "rouge_l_f", "epoch"])
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(1, args.epochs + 1):
            for batch in train_loader:
                ids, mask = batch["input_ids"].to(device), batch["attention_mask"].to(device)
                with torch.no_grad():
                    hidden = encoder(ids, mask).float()
                loss, _ = inverter.token_loss(hidden, ids, mask, args.loss_chunk_tokens)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at microstep {step + 1}")
                n = int(mask.sum())
                (loss * n).backward()
                window_tokens += n
                step += 1
                if step % accumulation == 0 or step == total:
                    for param in inverter.parameters():
                        param.grad.div_(window_tokens)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    window_tokens = 0
                    updates += 1
                train_csv.writerow([step, loss.item(), epoch, updates])
                del hidden, loss
                progress.update()
                if step % args.eval_every == 0 or step == total:
                    val_loss, score = evaluate(encoder, inverter, eval_loader, tokenizer, device, args.loss_chunk_tokens)
                    eval_csv.writerow([step, val_loss, score, epoch])
                    eval_log.flush()
                    train_log.flush()
                    progress.write(f"step {step}/{total}  val_loss {val_loss:.5f}  ROUGE-L-F {score:.5f}")
                    if score > best:
                        best = score
                        save_checkpoint(output / "best_GRU_attacker.pt", snapshot(epoch))
            if window_tokens == 0:
                save_checkpoint(output / "last_GRU_attacker.pt", snapshot(epoch))


def main(models=(*QWEN3, *QWEN25)):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", choices=models, default=models[0])
    parser.add_argument("--model-root", type=Path, default=Path("models"), help="Directory containing local checkpoints")
    parser.add_argument("--model-path", type=Path, help="Use this checkpoint directory directly")
    parser.add_argument("--output-dir", type=Path, help="Defaults to runs/<model> in the working directory")
    parser.add_argument("--codealpaca-csv", type=Path, default=SCRIPT_DIR / "codealpaca_test.csv")
    parser.add_argument("--cnn-csv", type=Path, default=SCRIPT_DIR / "CNN_Daily_sum_test.csv")
    parser.add_argument("--gpu", type=int, default=0, help="Index among visible CUDA devices")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=100, help="Interval in microsteps")
    parser.add_argument("--loss-chunk-tokens", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    args = parser.parse_args()
    if min(args.epochs, args.micro_batch_size, args.gradient_accumulation_steps, args.eval_batch_size,
           args.eval_every, args.loss_chunk_tokens) < 1:
        parser.error("Training counts and batch sizes must be positive")
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    args.model_path = (args.model_path or args.model_root / args.model).expanduser().resolve()
    args.output_dir = (args.output_dir or Path("runs") / args.model).expanduser().resolve()
    device = torch.device("cuda", args.gpu)
    torch.cuda.set_device(device)
    train(args, device)


if __name__ == "__main__":
    main()

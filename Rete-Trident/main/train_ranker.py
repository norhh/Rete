"""Fine-tune CodeBERT on masked variable uses in the repository's C sources."""

import argparse
import json
from pathlib import Path
import random
from time import monotonic

import torch
from torch.nn.functional import cross_entropy

from ranker_data import COREUTILS, load_examples, split_sources
from roberta_ranker import RobertaRanker


def batches(ranker, examples, size, rng):
    rows = []
    for example in examples:
        names = list(example.names)
        if rng is not None:
            rng.shuffle(names)
        encoded = ranker.encode(example.code, names)
        rows.append((encoded, names.index(example.target)))
    # Group similar lengths to minimize padding, then randomize training order.
    rows.sort(key=lambda row: len(row[0][0]))
    groups = [rows[i:i + size] for i in range(0, len(rows), size)]
    if rng is not None:
        rng.shuffle(groups)
    for group in groups:
        inputs, labels = zip(*group)
        yield inputs, torch.tensor(labels, device=ranker.device)


@torch.inference_mode()
def evaluate(ranker, examples, size, seed=None):
    ranker.model.eval()
    ranks = []
    fractions = []
    losses = []
    rng = random.Random(seed) if seed is not None else None
    for inputs, labels in batches(ranker, examples, size, rng):
        scores = ranker.scores(inputs)
        losses.append(cross_entropy(scores, labels, reduction="sum").item())
        correct = scores.gather(1, labels[:, None])
        batch_ranks = (1 + (scores > correct).sum(dim=1)).tolist()
        ranks.extend(batch_ranks)
        fractions.extend(rank / len(positions) for rank, (_, positions) in zip(batch_ranks, inputs))
    count = len(ranks)
    return {
        "examples": count,
        "loss": sum(losses) / count,
        "top1": ranks.count(1) / count,
        "top3": sum(rank <= 3 for rank in ranks) / count,
        "mrr": sum(1 / rank for rank in ranks) / count,
        "fraction_searched": sum(fractions) / count,
        "random_top1": sum(1 / len(item.names) for item in examples) / count,
    }


def dataset(files, *, contextual=False, flow=False):
    seen = set()
    # Keep the original file split and exclude duplicate examples in the extra sources.
    core_train = [path for path in files["train"] if path.is_relative_to(COREUTILS)]
    data = {"train": load_examples(core_train, seen, contextual=contextual, flow=flow)}
    for part in ("validation", "test"):
        data[part] = load_examples(files[part], seen, contextual=contextual, flow=flow)
    extra = [path for path in files["train"] if not path.is_relative_to(COREUTILS)]
    data["train"].extend(load_examples(extra, seen, contextual=contextual, flow=flow))
    return data


def train(args):
    started = monotonic()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    files = split_sources(args.seed, args.extended)
    data = dataset(files)
    print("Examples", {part: len(rows) for part, rows in data.items()})
    ranker = RobertaRanker(args.base, training=True)
    model = ranker.model
    print("Device", torch.cuda.get_device_name() if ranker.device.type == "cuda" else "CPU")
    model.roberta.requires_grad_(False)
    layers = model.roberta.encoder.layer[-args.layers:]
    layers.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": layers.parameters(), "lr": args.learning_rate},
        {"params": model.classifier.parameters(), "lr": 2e-4},
    ], weight_decay=0.01)
    steps = args.epochs * ((len(data["train"]) + args.batch_size - 1) // args.batch_size)
    warmup = max(1, steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, (steps - step) / (steps - warmup)))
    bf16 = ranker.device.type == "cuda" and torch.cuda.is_bf16_supported()
    report = {
        "base": str(args.base), "seed": args.seed, "batch_size": args.batch_size,
        "layers": args.layers, "epochs": args.epochs, "learning_rate": args.learning_rate,
        "files": {part: [str(path.relative_to(COREUTILS.parent)) for path in paths]
                  for part, paths in files.items()},
        "validation": [],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    best_fraction = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for step, (inputs, labels) in enumerate(
                batches(ranker, data["train"], args.batch_size, rng), 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=ranker.device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = cross_entropy(ranker.scores(inputs), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
            if step % 200 == 0 or step == 1:
                print(f"Epoch {epoch} step {step} loss {running_loss / step:.4f} "
                      f"elapsed {monotonic() - started:.0f}s")
        metrics = evaluate(ranker, data["validation"], args.batch_size)
        report["validation"].append(metrics)
        print("Validation", metrics)
        if metrics["fraction_searched"] < best_fraction:
            best_fraction = metrics["fraction_searched"]
            report["best_epoch"] = epoch
            model.save_pretrained(args.output, safe_serialization=True)
            ranker.tokenizer.save_pretrained(args.output)
    if ranker.device.type == "cuda":
        report["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    # Evaluate the saved checkpoint once on the untouched test files.
    del optimizer, scheduler, model, ranker
    ranker = RobertaRanker(args.output)
    report["test"] = evaluate(ranker, data["test"], args.batch_size, args.seed)
    report["test_sorted_candidates"] = evaluate(ranker, data["test"], args.batch_size)
    report["train_examples"] = len(data["train"])
    report["elapsed_seconds"] = round(monotonic() - started)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Test", report["test"])
    print("Saved", args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="microsoft/codebert-base-mlm",
                        help="pretrained RoBERTa model ID or local checkpoint directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extended", action="store_true", help="include bundled gnulib and gl sources")
    parser.add_argument("--layers", type=int, default=4, choices=range(1, 13))
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    train(args)

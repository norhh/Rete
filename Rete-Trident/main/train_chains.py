"""Fit the full-scope data-flow ranker, then fine-tune CodeBERT on masked chains."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
from time import monotonic

import lightgbm as lgb
import numpy as np
import torch
from torch.nn.functional import cross_entropy

from chain_features import features
from chain_ranker import ChainScorer
from ranker_data import COREUTILS, Language, Parser, examples, tree_sitter_c
from roberta_ranker import RobertaRanker
from train_context import metrics, validation_score
from train_ranker import dataset


@dataclass
class Query:
    prompt: str
    names: tuple
    target: int
    prior: np.ndarray
    order: np.ndarray


def files_for_training(base, wireshark, seed):
    report = json.loads((base / "metrics.json").read_text())
    split = {part: [COREUTILS.parent / file for file in names if file.startswith("src/")]
             for part, names in report["files"].items()}
    # A fresh training run uses the packaged holdout even before a base benchmark exists.
    benchmark = base / "benchmark.json"
    if not benchmark.is_file():
        benchmark = Path(__file__).resolve().parents[1] / "models/codebert-chains/benchmark.json"
    reference = json.loads(benchmark.read_text())
    frozen = set(reference["wireshark"]["files"])
    paths = []
    for path in sorted(wireshark.rglob("*.c")):
        if path.relative_to(wireshark).as_posix() in frozen or path.stat().st_size > 250000:
            continue
        with path.open("rb") as f:
            header = f.read(800).lower()
        if not any(marker in header for marker in (b"generated", b"do not edit", b"do not modify")):
            paths.append(path)
    random.Random(seed).shuffle(paths)
    return split, {"prior": paths[:52], "neural": paths[52:92], "validation": paths[92:104]}


def typed_examples(paths, rng, limit):
    parser = Parser(Language(tree_sitter_c.language()))
    result = []
    for path in paths:
        rows = [item for item in examples(path.read_bytes(), parser, typed=True, flow=True)
                if len(item.names) > 1]
        # Sample per file so that a single protocol cannot dominate fine-tuning.
        result.extend(rng.sample(rows, min(len(rows), limit)))
    return result


def feature_matrix(items):
    sizes = np.asarray([len(item.names) for item in items])
    labels = np.zeros(sizes.sum(), dtype=np.int32)
    rows = []
    offset = 0
    for i, item in enumerate(items):
        labels[offset + item.names.index(item.target)] = 1
        rows.extend(features(item.context, item.code, item.names))
        offset += sizes[i]
        if (i + 1) % 5000 == 0:
            print("Extracted chains", i + 1, "of", len(items))
    return np.asarray(rows, dtype=np.float32), labels, sizes


def fit_prior(output, train, validation, seed):
    train_rows, labels, sizes = feature_matrix(train)
    valid_rows, valid_labels, valid_sizes = feature_matrix(validation)
    training = lgb.Dataset(train_rows, label=labels, group=sizes)
    valid = lgb.Dataset(valid_rows, label=valid_labels, group=valid_sizes, reference=training)
    model = lgb.train({
        "objective": "lambdarank", "metric": "None", "num_leaves": 47,
        "learning_rate": 0.06, "min_data_in_leaf": 60, "lambda_l2": 1.0,
        "seed": seed, "num_threads": 6, "verbosity": -1,
    }, training, num_boost_round=350, valid_sets=[valid], feval=validation_score,
        callbacks=[lgb.early_stopping(25), lgb.log_evaluation(25)])
    model.save_model(str(output / "chains.txt"))
    (output / "chains.json").write_text(json.dumps({"weight": 0.0}))
    return ChainScorer(output)


def queries(scorer, items):
    result = []
    for item in items:
        prompt, order, prior = scorer.plan(item.context, item.code, item.names)
        result.append(Query(prompt, item.names, item.names.index(item.target), prior, order))
    return result


def batches(ranker, samples, size, rng=None):
    encoded = []
    for query in samples:
        order = query.order.copy()
        if rng is not None:
            if query.target not in order:
                # Include the positive and the strongest competing candidates in training.
                order[-1] = query.target
            rng.shuffle(order)
        item = ranker.encode(query.prompt, [query.names[i] for i in order])
        encoded.append((item, query, order))
    encoded.sort(key=lambda row: len(row[0][0]))
    groups = [encoded[i:i + size] for i in range(0, len(encoded), size)]
    if rng is not None:
        rng.shuffle(groups)
    for group in groups:
        yield zip(*group)


@torch.inference_mode()
def evaluate(ranker, samples, size, weights):
    ranker.model.eval()
    fractions = {weight: [] for weight in weights}
    ranks = {weight: [] for weight in weights}
    for inputs, group, orders in batches(ranker, samples, size):
        scores = ranker.scores(inputs).cpu().numpy()
        for query, order, logits in zip(group, orders, scores):
            for weight in weights:
                values = ChainScorer.combine(query.prior, order, logits[:len(order)], weight)
                target = values[query.target]
                rank = 1 + np.count_nonzero(values > target)
                rank += np.count_nonzero(values[:query.target] == target)
                ranks[weight].append(rank)
                fractions[weight].append(rank / len(query.names))
    return {weight: {"examples": len(samples),
                     "fraction_searched": float(np.mean(fractions[weight])),
                     "top1": float(np.mean(np.asarray(ranks[weight]) == 1)),
                     "top3": float(np.mean(np.asarray(ranks[weight]) <= 3))}
            for weight in weights}


def fine_tune(args, training, validation):
    ranker = RobertaRanker(args.base, training=True)
    model = ranker.model
    model.roberta.requires_grad_(False)
    layers = model.roberta.encoder.layer[-4:]
    layers.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": layers.parameters(), "lr": 1e-5},
        {"params": model.classifier.parameters(), "lr": 5e-5},
    ], weight_decay=0.01)
    steps = args.epochs * ((len(training) + args.batch_size - 1) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[1e-5, 5e-5], total_steps=steps, pct_start=0.1, cycle_momentum=False)
    rng = random.Random(args.seed)
    bf16 = ranker.device.type == "cuda" and torch.cuda.is_bf16_supported()
    weights = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5)
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for step, (inputs, group, orders) in enumerate(batches(ranker, training, args.batch_size, rng), 1):
            targets = torch.tensor([int(np.flatnonzero(order == query.target)[0])
                                    for query, order in zip(group, orders)], device=ranker.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(ranker.device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = cross_entropy(ranker.scores(inputs), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if step % 100 == 0 or step == 1:
                print("Epoch", epoch, "step", step, "loss", round(loss.item(), 4))
        results = evaluate(ranker, validation, args.batch_size, weights)
        weight = min(weights, key=lambda w: results[w]["fraction_searched"])
        print("Validation", epoch, "weight", weight, results[weight])
        history.append(results)
        if results[weight]["fraction_searched"] < best:
            best = results[weight]["fraction_searched"]
            model.save_pretrained(args.output, safe_serialization=True)
            ranker.tokenizer.save_pretrained(args.output)
            (args.output / "chains.json").write_text(json.dumps({"weight": weight, "epoch": epoch}))
    return history


def train(args):
    start = monotonic()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    core, ws = files_for_training(args.base, args.wireshark, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    data = dataset(core, contextual=True, flow=True)
    prior = data["train"] + typed_examples(ws["prior"], rng, 400)
    validation = data["validation"] + typed_examples(ws["validation"], rng, 250)
    print("Data-flow training", len(prior), "validation", len(validation))
    scorer = fit_prior(args.output, prior, validation, args.seed)
    del prior
    training = data["train"] + typed_examples(ws["neural"], rng, 400)
    print("Fine-tuning examples", len(training))
    history = fine_tune(args, queries(scorer, training), queries(scorer, validation))
    ranker = RobertaRanker(args.output)
    test = queries(ranker.context_model, data["test"])
    results = evaluate(ranker, test, args.batch_size, (0.0, ranker.context_model.weight))
    print("Held-out Coreutils", results)
    report = {"base": str(args.base), "seed": args.seed, "training_examples": len(training),
              "validation": history, "test": results, "elapsed_seconds": round(monotonic() - start),
              "files": {part: [str(path.relative_to(COREUTILS.parent)) for path in paths]
                        for part, paths in core.items()},
              "wireshark": {part: [str(path.relative_to(args.wireshark)) for path in paths]
                            for part, paths in ws.items()}}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--wireshark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=44)
    args = parser.parse_args()
    train(args)

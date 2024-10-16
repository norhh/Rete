"""Fit the context scorer for a fine-tuned CodeBERT variable ranker."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from ranker_data import COREUTILS
from roberta_ranker import RobertaRanker
from train_ranker import dataset


@torch.inference_mode()
def collect(ranker, examples, batch_size, *, with_features=True):
    sizes = np.array([len(item.names) for item in examples])
    offsets = np.r_[0, sizes.cumsum()]
    labels = np.zeros(offsets[-1], dtype=np.int32)
    logits = np.empty(offsets[-1], dtype=np.float32)
    queries = []
    for i, item in enumerate(examples):
        labels[offsets[i] + item.names.index(item.target)] = 1
        for k in range(0, len(item.names), 30):
            names = item.names[k:k + 30]
            queries.append((offsets[i] + k, ranker.encode(item.code, names)))
    # Keep similarly sized inputs together, then restore the original candidate order.
    queries.sort(key=lambda query: len(query[1][0]))
    for i in range(0, len(queries), batch_size):
        batch = queries[i:i + batch_size]
        scores = ranker.scores([encoded for _, encoded in batch]).cpu().numpy()
        for (start, (_, positions)), values in zip(batch, scores):
            count = len(positions)
            logits[start:start + count] = values[:count]
    if not with_features:
        return logits, labels, sizes
    rows = []
    for i, item in enumerate(examples):
        scores = logits[offsets[i]:offsets[i + 1]]
        rows.extend(item.context.rows(item.code, item.names, scores))
    return np.asarray(rows, dtype=np.float32), labels, sizes


def metrics(scores, labels, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    targets = scores[labels == 1]
    target_scores = np.repeat(targets, sizes)
    # Break ties in the same name order as ReteEnumerator.
    before_target = np.arange(len(scores)) < np.repeat(np.flatnonzero(labels), sizes)
    preceding = (scores > target_scores) | ((scores == target_scores) & before_target)
    ranks = 1 + np.add.reduceat(preceding, starts)
    return {
        "examples": len(sizes),
        "top1": float(np.mean(ranks == 1)),
        "top3": float(np.mean(ranks <= 3)),
        "fraction_searched": float(np.mean(ranks / sizes)),
        "mrr": float(np.mean(1 / ranks)),
        "best_possible_fraction": float(np.mean(1 / sizes)),
    }


def validation_score(scores, data):
    result = metrics(scores, data.get_label(), data.get_group())
    return "fraction_searched", result["fraction_searched"], False


def train(path):
    report = json.loads((path / "metrics.json").read_text())
    root = COREUTILS.parent if "layers" in report else COREUTILS
    files = {part: [root / file for file in names]
             for part, names in report["files"].items()}
    examples = dataset(files, contextual=True)
    ranker = RobertaRanker(path)
    batch_size = report["batch_size"]
    print("Collecting features for", len(examples["train"]), "training examples")
    train_rows, labels, sizes = collect(ranker, examples["train"], batch_size)
    training = lgb.Dataset(train_rows, label=labels, group=sizes)
    val_rows, val_labels, val_sizes = collect(ranker, examples["validation"], batch_size)
    validation = lgb.Dataset(val_rows, label=val_labels, group=val_sizes, reference=training)
    params = {
        "objective": "lambdarank", "metric": "None", "num_leaves": 31,
        "learning_rate": 0.06, "min_data_in_leaf": 100, "lambda_l2": 1.0,
        "seed": report["seed"], "num_threads": 4, "verbosity": -1,
    }
    model = lgb.train(params, training, num_boost_round=250, valid_sets=[validation],
                      feval=validation_score, callbacks=[lgb.early_stopping(20),
                                                         lgb.log_evaluation(20)])
    model.save_model(str(path / "context.txt"))
    test_rows, test_labels, test_sizes = collect(ranker, examples["test"], batch_size)
    bare = metrics(test_rows[:, 0], test_labels, test_sizes)
    contextual = metrics(model.predict(test_rows), test_labels, test_sizes)
    result = {"iterations": model.best_iteration, "expression_only": bare,
              "with_context": contextual}
    print(json.dumps(result, indent=2))
    (path / "context_metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    train(args.model)

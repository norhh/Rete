"""Compare saved rankers on type-matched variables in the referenced C snapshots."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from tree_sitter import Language, Parser
import tree_sitter_c

from ranker_data import examples
from roberta_ranker import RobertaRanker
from train_context import collect, metrics


def wireshark_files(root, seed):
    database = Path(__file__).resolve().parents[2] / "rete-feature-extracter/wireshark_compile_commands.json"
    files = sorted({root / Path(row["file"]).relative_to("/rete/wireshark")
                    for row in json.loads(database.read_text()) if row["file"].endswith(".c")})
    candidates = []
    for path in files:
        if path.is_file():
            with path.open("rb") as source:
                header = source.read(800).lower()
            if not any(marker in header for marker in (b"generated", b"do not edit", b"do not modify")):
                candidates.append(path)
    return sorted(random.Random(seed).sample(candidates, 64))


def benchmark(files, original, improved):
    parser = Parser(Language(tree_sitter_c.language()))
    results = []
    for path in files:
        results.extend(examples(path.read_bytes(), parser, typed=True))
    print("Ranking", len(results), "uses in", len(files), "files")
    rows, labels, sizes = collect(improved, results, 64)
    previous, _, _ = collect(original, results, 64, with_features=False)
    scores = improved.context_model.model.predict(rows, num_threads=4)
    output = {"single_candidate": int(np.sum(sizes == 1)), "mean_candidates": float(np.mean(sizes))}
    for name, values in (("original", previous), ("expression_only", rows[:, 0]),
                         ("with_context", scores)):
        output[name] = metrics(values, labels, sizes)
        # Report nontrivial decisions separately from forced single-candidate completions.
        selected = np.repeat(sizes > 1, sizes)
        output[name + "_multiple_candidates"] = metrics(
            values[selected], labels[selected], sizes[sizes > 1])
    return output


def benchmark_chains(model, reference, roots):
    """Keep the original candidate lists and evaluate the new scorer on every hole."""
    from train_chains import evaluate, queries
    parser = Parser(Language(tree_sitter_c.language()))
    results = {}
    for name, root in roots.items():
        baseline = reference[name]
        samples = []
        for file in baseline["files"]:
            samples.extend(examples((root / file).read_bytes(), parser, typed=True, flow=True))
        expected = baseline["all"] if "all" in baseline else baseline["with_context"]
        if len(samples) != expected["examples"]:
            raise ValueError(f"{name} sample count differs from the original benchmark")
        # A forced singleton has rank one regardless of the model.
        eligible = [item for item in samples if len(item.names) > 1]
        print("Ranking", len(eligible), "of", len(samples), name, "uses")
        ranked = queries(model.context_model, eligible)
        weight = model.context_model.weight
        subsets = {"multiple_candidates": ranked,
                   "large_scopes": [q for q in ranked if len(q.names) >= 100]}
        output = {"files": baseline["files"], "snapshot": root.name}
        for subset, rows in subsets.items():
            if not rows:
                continue
            metrics_by_weight = evaluate(model, rows, 48, (0.0, weight))
            output[subset] = dict(metrics_by_weight[weight])
            output[subset]["best_possible_fraction"] = float(np.mean([1 / len(q.names) for q in rows]))
            output[subset]["data_flow_only"] = metrics_by_weight[0.0]
            print(name, subset, output[subset])
        multi = output["multiple_candidates"]
        singletons = len(samples) - len(eligible)
        output["all"] = {"examples": len(samples)}
        for metric in ("top1", "top3", "fraction_searched", "best_possible_fraction"):
            output["all"][metric] = (multi[metric] * len(eligible) + singletons) / len(samples)
        results[name] = output
    return results


def main(args):
    report = json.loads((args.model / "metrics.json").read_text())
    improved = RobertaRanker(args.model)
    if improved.use_chains:
        reference_dir = args.previous or Path(__file__).resolve().parents[1] / "models/codebert-chains"
        reference = json.loads((reference_dir / "benchmark.json").read_text())
        results = benchmark_chains(improved, reference,
                                   {"coreutils": args.coreutils, "wireshark": args.wireshark})
        destination = args.output or args.model / "benchmark.json"
        destination.write_text(json.dumps(results, indent=2) + "\n")
        return
    if args.previous is None:
        raise ValueError("the expression ranker benchmark requires --previous")
    old = RobertaRanker(args.previous)
    if improved.device.type == "cuda" and torch.cuda.is_bf16_supported():
        old.model.to(torch.bfloat16)
        improved.model.to(torch.bfloat16)
    if improved.context_model is None:
        raise ValueError("the improved checkpoint needs a fitted context scorer")
    coreutils = [args.coreutils / name for name in report["files"]["test"]]
    ws = wireshark_files(args.wireshark, report["seed"])
    results = {"seed": report["seed"], "typing": "declared type and pointer depth",
               "precision": str(improved.model.dtype)}
    for name, files, root in (("coreutils", coreutils, args.coreutils),
                              ("wireshark", ws, args.wireshark)):
        results[name] = benchmark(files, old, improved)
        results[name]["files"] = [str(path.relative_to(root)) for path in files]
        results[name]["snapshot"] = root.name
        print(name, results[name]["with_context"])
    destination = args.output or args.model / "benchmark.json"
    destination.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="result file, defaults to benchmark.json in the model directory")
    parser.add_argument("--previous", type=Path,
                        help="earlier ranker for comparison or reference benchmark directory")
    parser.add_argument("--coreutils", type=Path, required=True)
    parser.add_argument("--wireshark", type=Path, required=True)
    main(parser.parse_args())

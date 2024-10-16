"""RETE variable probabilities from a JSON table or a trained RoBERTa checkpoint."""

import json
from pathlib import Path


class ChainRanker:
    def __init__(self, model=None):
        self.path = Path(model) if model else None
        self.table = None
        self.neural = None
        if self.path is not None and self.path.is_dir():
            from roberta_ranker import RobertaRanker
            self.neural = RobertaRanker(self.path)
        elif self.path is not None:
            with self.path.open(encoding="utf-8") as stream:
                self.table = json.load(stream)
            if not isinstance(self.table, dict):
                raise ValueError("ranker probability file must be a JSON object")

    def has_models(self):
        if self.neural is not None:
            return True
        return (self.table is not None
                and bool(self.table.get("default") or self.table.get("contexts")))

    def set_source_context(self, location):
        if self.neural is None or self.neural.context_model is None:
            raise ValueError("the checkpoint needs a trained context scorer")
        from ranker_data import source_context
        path, sep, line = location.rpartition(":")
        if not sep or not line.isdecimal() or int(line) < 1:
            raise ValueError("use a C file and a one-based line number, e.g. source.c:42")
        self.neural.context = source_context(path, int(line), flow=self.neural.use_chains)

    def probabilities(self, template_code, hole_path, candidate_names):
        if not self.has_models():
            raise ValueError("a trained ranker or probability export is required")
        if self.neural is not None:
            return self.neural.probabilities(template_code, candidate_names)
        contexts = self.table.get("contexts", {})
        path_key = template_code + "@" + "/".join(hole_path)
        weights = contexts.get(path_key, contexts.get(template_code,
                                                        self.table.get("default", {})))
        if not isinstance(weights, dict):
            raise ValueError(f"invalid probabilities for {path_key}")
        if not weights:
            raise ValueError(f"no variable probabilities for {path_key}")
        result = {}
        for name in candidate_names:
            if name not in weights:
                continue
            probability = float(weights[name])
            if not 0 < probability <= 1:
                raise ValueError(f"probability for {name} must be in (0, 1]")
            result[name] = probability
        return result

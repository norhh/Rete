"""Use data flow to order the full scope and CodeBERT to refine its leading candidates."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from chain_features import features, masked_prompt


class ChainScorer:
    def __init__(self, path):
        path = Path(path)
        self.model = lgb.Booster(model_file=str(path / "chains.txt"))
        self.weight = json.loads((path / "chains.json").read_text())["weight"]

    def plan(self, context, code, names):
        rows = np.asarray(list(features(context, code, names)), dtype=np.float32)
        prior = self.model.predict(rows, num_threads=1)
        order = np.argsort(-prior, kind="stable")[:16]
        prompt = masked_prompt(context, code, [names[i] for i in order])
        return prompt, order, prior

    @staticmethod
    def combine(prior, order, logits, weight):
        """Retain every candidate, including those outside the neural window."""
        result = prior.copy()
        centered = logits - np.mean(logits)
        result[order] += weight * centered
        return result

    def scores(self, ranker, context, code, names):
        prompt, order, prior = self.plan(context, code, names)
        inputs = ranker.encode(prompt, [names[i] for i in order])
        logits = ranker.scores([inputs])[0].cpu().numpy()
        return self.combine(prior, order, logits, self.weight)

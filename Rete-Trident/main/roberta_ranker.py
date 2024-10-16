"""Listwise variable ranking with a RoBERTa token classification head."""

from functools import lru_cache
import re
from pathlib import Path

import torch
from transformers import RobertaForTokenClassification, RobertaTokenizerFast


class RobertaRanker:
    def __init__(self, path, *, training=False):
        weights = Path(path) / "model.safetensors"
        if weights.is_file():
            with weights.open("rb") as stream:
                if stream.read(8) == b"version ":
                    raise ValueError("run git lfs pull to retrieve the ranker checkpoint")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = RobertaTokenizerFast.from_pretrained(path, local_files_only=not training)
        options = {"num_labels": 1} if training else {"local_files_only": True}
        model, loading = RobertaForTokenClassification.from_pretrained(
            path, weights_only=True, output_loading_info=True, **options)
        if model.num_labels != 1 or (not training and loading["missing_keys"]):
            raise ValueError("expected a complete RoBERTa checkpoint with one score per candidate")
        self.model = model.to(self.device).eval()
        self.context = None
        self.context_model = None
        self.use_chains = not training and (Path(path) / "chains.txt").is_file()
        if self.use_chains:
            from chain_ranker import ChainScorer
            self.context_model = ChainScorer(path)
        elif not training and (Path(path) / "context.txt").is_file():
            from variable_context import ContextRanker
            self.context_model = ContextRanker(path)

    @lru_cache(maxsize=8192)
    def name_ids(self, name):
        return self.tokenizer.encode(" " + name, add_special_tokens=False)[:14]

    def encode(self, code, names):
        """Use a separator after each name as the position for its score."""
        tok = self.tokenizer
        context = tok.encode(code, add_special_tokens=False)
        if tok.mask_token_id not in context:
            raise ValueError("the template must contain a <mask> token")
        mask = context.index(tok.mask_token_id)
        candidates = [self.name_ids(name) for name in names]
        # Account for the three framing tokens and one separator per candidate.
        capacity = self.model.config.max_position_embeddings - tok.pad_token_id - 1
        available = capacity - 3 - sum(len(tokens) + 1 for tokens in candidates)
        if available < 1:
            raise ValueError("too many candidates for one RoBERTa input")
        window = min(64, available)
        start = max(0, min(mask - window // 2, len(context) - window))
        ids = [tok.bos_token_id, *context[start:start + window], tok.eos_token_id, tok.eos_token_id]
        positions = []
        for tokens in candidates:
            ids.extend(tokens)
            positions.append(len(ids))
            ids.append(tok.eos_token_id)
        return ids, positions

    def scores(self, batch):
        length = max(len(ids) for ids, _ in batch)
        width = max(len(positions) for _, positions in batch)
        pad = self.tokenizer.pad_token_id
        inputs = torch.tensor([ids + [pad] * (length - len(ids)) for ids, _ in batch],
                              device=self.device)
        indices = torch.tensor([pos + [0] * (width - len(pos)) for _, pos in batch],
                               device=self.device)
        logits = self.model(input_ids=inputs, attention_mask=inputs.ne(pad)).logits
        scores = logits.squeeze(-1).gather(1, indices).float()
        return scores.masked_fill(indices.eq(0), float("-inf"))

    @torch.inference_mode()
    def probabilities(self, code, names):
        names = sorted(set(names))
        if not names:
            return {}
        if len(names) == 1:
            return {names[0]: 1.0}
        if "<mask>" not in code:
            code, replaced = re.subn(r"\bhole\b", "<mask>", code, count=1)
            if not replaced:
                code += " <mask>"
        if self.use_chains and self.context is not None:
            scores = torch.as_tensor(self.context_model.scores(
                self, self.context, code, names), dtype=torch.float32)
        else:
            # A long candidate list may exceed the encoder's context window.
            batch = [self.encode(code, names[i:i + 30]) for i in range(0, len(names), 30)]
            scores = torch.cat([self.scores(batch[i:i + 32]).flatten()
                                for i in range(0, len(batch), 32)])[:len(names)]
            if self.context is not None:
                scores = torch.as_tensor(self.context_model.scores(
                    self.context, code, names, scores.tolist()), dtype=torch.float32)
        values = scores.softmax(dim=0).clamp_min(1e-12)
        return dict(zip(names, (values / values.sum()).tolist()))

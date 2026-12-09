"""Score true next-token choices or every token of a locked critical region."""

from collections import defaultdict
import numpy as np
import torch


class CaseOracle:
    def __init__(self, model, case, data, batch):
        self.model = model
        self.case = case
        self.batch = batch
        self.prompts = data["prompts"]
        self.gold = data["gold"]
        tok = model.tokenizer
        self.tokens = tok(self.prompts, add_special_tokens=False)["input_ids"]
        if len(set(map(tuple, self.tokens))) != len(self.tokens):
            raise ValueError(f"Tokenizer collapses edits in {case['case_id']}")
        self.steps = []
        self.answers = []
        if data["targets"] is not None:
            joined = tok(
                [p + t for p, t in zip(self.prompts, data["targets"], strict=True)],
                add_special_tokens=False,
            )["input_ids"]
            for prefix, full in zip(self.tokens, joined):
                self._continuation(prefix, full)
                self.steps.append([(full[:k], full[k]) for k in range(len(prefix), len(full))])
        else:
            # Check every candidate in context. Merging at the prefix boundary would change the experiment.
            for word in case["answer_words"]:
                joined = tok([p + word for p in self.prompts], add_special_tokens=False)[
                    "input_ids"
                ]
                for prefix, full in zip(self.tokens, joined):
                    self._continuation(prefix, full)
                    if len(full) != len(prefix) + 1:
                        raise ValueError(f"Candidate {word!r} is not one token")
                ids = {r[-1] for r in joined}
                if len(ids) != 1:
                    raise ValueError("Answer ID depends on context")
                self.answers.append(ids.pop())
            if len(set(self.answers)) != len(self.answers):
                raise ValueError("Duplicate answer token")
        self.top_ids = None

    @staticmethod
    def _continuation(prefix, full):
        if len(full) <= len(prefix) or full[: len(prefix)] != prefix:
            raise ValueError("Invalid critical-region token boundary")

    def score(self, indices, *, details=False):
        ids = np.asarray(indices, int)
        scores = np.zeros(len(ids))
        mass = np.zeros(len(ids))
        winner = np.zeros(len(ids), int)
        unrestricted = np.zeros(len(ids), int)
        top = None
        grouped = defaultdict(list)
        if details and self.case["panel"] == "qa":
            intact = self.model.logits([self.tokens[self.case["intact_index"]]])[0]
            self.top_ids = intact.topk(128).indices
            top = np.empty((len(ids), 129), np.float32)
        for j, i in enumerate(ids):
            for tokens, target in self.steps[i] if self.steps else [(self.tokens[i], None)]:
                grouped[len(tokens)].append((j, tokens, target))
        for group in grouped.values():
            for start in range(0, len(group), self.batch):
                pack = group[start : start + self.batch]
                pos, rows, labels = zip(*pack)
                logits = self.model.logits(rows)
                index = np.asarray(pos)
                ln = logits.logsumexp(1)
                if self.steps:
                    targets = torch.tensor(labels, device=logits.device)
                    np.add.at(
                        scores, index, (ln - logits.gather(1, targets[:, None])[:, 0]).cpu().numpy()
                    )
                else:
                    ans = logits[:, self.answers]
                    column = self.case.get("gold_index", 1)
                    scores[index] = ans.softmax(1)[:, column].cpu().numpy()
                    if details:
                        mass[index] = (ans.logsumexp(1) - ln).exp().cpu().numpy()
                        winner[index] = ans.argmax(1).cpu().numpy()
                        unrestricted[index] = logits.argmax(1).cpu().numpy()
                        if top is not None:
                            p = (logits[:, self.top_ids] - ln[:, None]).exp().cpu().numpy()
                            top[index, :128] = p
                            top[index, 128] = np.maximum(0, 1 - p.sum(1))
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite endpoint")
        if not details:
            return scores
        result = dict(values=scores, token_lengths=np.array([len(self.tokens[i]) for i in ids]))
        if self.answers:
            result.update(
                answer_ids=self.answers,
                answer_mass=mass,
                choice_winner=winner,
                top1_id=unrestricted,
            )
        if self.gold is not None:
            result["gold"] = np.asarray(self.gold).reshape(-1)[ids]
        if top is not None:
            result.update(top128_other=top, top128_ids=self.top_ids.cpu().numpy())
        return result

"""Text-only next-token evaluation and a shared cache of output views."""

from collections import OrderedDict
from time import monotonic

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


TARGETS = {
    **{f'top{k}_other': 'probability' for k in (5, 16, 32, 64, 128)},
    'choice_probability': 'probability', 'choice_shift': 'vector', 'gold_log_odds': 'scalar',
    'entropy': 'scalar', 'top32_log_probability': 'vector', 'top32_centered_logit': 'vector',
    'temperature_half': 'probability', 'temperature_two': 'probability',
    'full_probability': 'probability',
}

LOADERS = {
    'qwen3_5': AutoModelForImageTextToText,
    'gemma4': AutoModelForImageTextToText,
    'llama': AutoModelForCausalLM,
}


def get_device(name):
    if name == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Metal is unavailable in this process')
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this process')
    return name


def _mps_supports_bfloat16():
    try:
        torch.ones((), dtype=torch.bfloat16, device='mps').item()
    except (RuntimeError, TypeError):
        return False
    return True


def resolve_execution(device, dtype, spec=None):
    """Resolve the requested hardware and inference precision for a checkpoint."""
    device = get_device(device)
    if dtype != 'auto':
        resolved = getattr(torch, dtype, None)
        if not isinstance(resolved, torch.dtype) or not resolved.is_floating_point:
            raise ValueError(f'Unsupported floating point dtype: {dtype!r}')
        return device, resolved

    model_type = 'qwen3_5' if spec is None else spec.model_type
    if device == 'cpu':
        return device, torch.float32
    if model_type == 'qwen3_5':
        return device, torch.float16
    if device == 'cuda' and torch.cuda.is_bf16_supported(including_emulation=False):
        return device, torch.bfloat16
    if model_type == 'gemma4':
        return device, torch.bfloat16 if device == 'mps' and _mps_supports_bfloat16() else torch.float32
    return device, torch.float16


class NextTokenModel:
    def __init__(self, path, device='auto', dtype='float16', spec=None):
        self.device, self.dtype = resolve_execution(device, dtype, spec)
        self.spec = spec
        expected = 'qwen3_5' if spec is None else spec.model_type
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        if config.model_type != expected or expected not in LOADERS:
            raise ValueError(f'Expected a supported {expected} checkpoint, found {config.model_type}')
        self.tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
        if not self.tokenizer.is_fast:
            raise ValueError('This study requires a fast tokenizer for token offsets')
        self.bos_token_id = None if expected == 'qwen3_5' else self.tokenizer.bos_token_id
        if expected != 'qwen3_5' and self.bos_token_id is None:
            raise ValueError(f'The {expected} tokenizer must define a beginning-of-sequence token')
        attention = {'text_config': 'sdpa', 'audio_config': 'eager'} if expected == 'gemma4' else 'sdpa'
        self.model = LOADERS[expected].from_pretrained(
            path, config=config, dtype=self.dtype, attn_implementation=attention, local_files_only=True,
            use_safetensors=True,
        ).eval().to(self.device)
        self.vocab = self.model.config.get_text_config().vocab_size
        self.rows = self.forwards = self.tokens = 0
        self.seconds = 0.

    @torch.inference_mode()
    def logits(self, rows):
        """Score raw scaffold rows, adding any fixed model prefix at inference."""
        start = monotonic()
        rows = np.asarray(rows)
        ids = torch.as_tensor(rows, device=self.device, dtype=torch.long)
        if self.bos_token_id is not None:
            ids = torch.cat((ids.new_full((len(ids), 1), self.bos_token_id), ids), dim=1)
        kwargs = {}
        if (rows < 0).any():
            if (rows == -1).any() or (rows[:, -1] < 0).any():
                raise ValueError('Delete -1 sentinels before inference and keep the prediction position visible')
            # -2-token_id denotes the original token with its key/value hidden. The original
            # absolute position must survive an internal gap, including an optional BOS.
            visible = ids >= 0
            kwargs = dict(attention_mask=visible.long(),
                          position_ids=torch.arange(ids.shape[1], device=ids.device).expand_as(ids))
            ids = torch.where(visible, ids, -2-ids)
        result = self.model(input_ids=ids, use_cache=False, logits_to_keep=1, **kwargs).logits[:, -1].float()
        finite = torch.isfinite(result).all()
        if self.device == 'mps':
            torch.mps.synchronize()
        elif self.device == 'cuda':
            torch.cuda.synchronize()
        if not finite.item():
            raise FloatingPointError(f'Nonfinite {self.model.config.model_type} next-token logits in {self.dtype}')
        self.seconds += monotonic()-start
        self.rows += len(rows)
        self.tokens += ids.numel()
        self.forwards += 1
        return result

    def counters(self):
        return dict(model_rows=self.rows, model_forwards=self.forwards, model_tokens=self.tokens,
                    model_seconds=self.seconds)


class PromptOracle:
    """Cache exact output coordinates across losses, donors and groupings."""

    def __init__(self, model, original, choice_ids, gold, *, targets, cache_entries=16000,
                 full_cache_mib=256, frozen_top_ids=None):
        choice_ids = list(map(int, choice_ids))
        self.model = model
        self.cache_entries = cache_entries
        self.full_capacity = int(full_cache_mib * 2**20 // (4*model.vocab))
        self.cache, self.full_cache = OrderedDict(), OrderedDict()
        self.hits = 0
        self.targets = set(targets)
        self.need_full = 'full_probability' in self.targets
        native = model.logits(np.asarray(original)[None, :])
        ordered = np.argsort(-native[0].cpu().numpy(), kind='stable')
        native_top = ordered[:128].tolist()
        self.top_ids = native_top if frozen_top_ids is None else list(frozen_top_ids)
        if (len(self.top_ids) != len(native_top) or len(set(self.top_ids)) != len(native_top)
                or any(not 0 <= token < model.vocab for token in self.top_ids)):
            raise ValueError('Frozen coordinates must be distinct token IDs from this vocabulary')
        self.top = torch.as_tensor(self.top_ids, dtype=torch.long, device=model.device)
        self.choices = torch.as_tensor(choice_ids, dtype=torch.long, device=model.device)
        self.choice_count = len(choice_ids)
        self.gold, self.gold_id = gold, int(choice_ids[gold])
        self.distractors = torch.as_tensor([value for i, value in enumerate(choice_ids) if i != gold],
                                            dtype=torch.long, device=model.device)
        views, full = self._views(native, self.need_full)
        key = self.key(original)
        self.cache[key] = {name: values[0] for name, values in views.items()}
        if full is not None and self.full_capacity:
            self.full_cache[key] = full[0].copy()
        probs = native.softmax(-1)[0].cpu().numpy()
        choice_conditional = views['choice_probability'][0]
        constrained = int(choice_conditional.argmax())
        rank = int(np.flatnonzero(ordered == self.gold_id)[0])+1
        self.native = dict(
            gold_index=int(gold), gold_token_id=self.gold_id, gold_rank=rank,
            choice_ids=list(map(int, choice_ids)), choice_probs=choice_conditional.tolist(),
            choice_raw_probs=probs[choice_ids].tolist(), answer_mass=float(probs[choice_ids].sum()),
            constrained_prediction=constrained, constrained_correct=constrained == gold,
            unrestricted_prediction=int(ordered[0]), unrestricted_correct=int(ordered[0]) == self.gold_id,
            unrestricted_top1_probability=float(probs[ordered[0]]), gold_probability=float(probs[self.gold_id]),
            top1_text=model.tokenizer.decode(int(ordered[0])), top_ids=native_top,
            top_probs=probs[ordered[:128]].tolist(),
            gold_log_odds=float(views['gold_log_odds'][0, 0]),
        )
        if frozen_top_ids is not None:
            self.native['reference_top_ids'] = self.top_ids
            self.native['reference_top_probs'] = probs[self.top_ids].tolist()

    @staticmethod
    def key(row):
        return np.ascontiguousarray(row, dtype=np.int32).tobytes()

    @torch.inference_mode()
    def _views(self, logits, full):
        def remainder(values, k):
            selected = values[:, :k]
            return torch.cat((selected, (1-selected.sum(-1, keepdim=True)).clamp_min(0)), dim=1)

        choice_logits = logits.index_select(1, self.choices)
        views = {'choice_probability': choice_logits.softmax(-1),
                 'gold_log_odds': (logits[:, self.gold_id] -
                                   logits.index_select(1, self.distractors).logsumexp(-1))[:, None]}
        top_sizes = [k for k in (5, 16, 32, 64, 128) if f'top{k}_other' in self.targets]
        top_prob = bool(top_sizes) or 'top32_log_probability' in self.targets
        need_full = full or 'entropy' in self.targets
        need_z = top_prob or need_full or 'choice_raw_probability' in self.targets
        log_z = logits.logsumexp(-1, keepdim=True) if need_z else None
        if top_prob:
            top_logp = logits.index_select(1, self.top) - log_z
            if top_sizes:
                top = top_logp.exp()
                views.update({f'top{k}_other': remainder(top, k) for k in top_sizes})
            if 'top32_log_probability' in self.targets:
                views['top32_log_probability'] = top_logp[:, :32]
        if 'choice_raw_probability' in self.targets:
            views['choice_raw_probability'] = (choice_logits - log_z).exp()
        if 'top32_centered_logit' in self.targets:
            views['top32_centered_logit'] = logits.index_select(1, self.top[:32]) - logits.mean(-1, keepdim=True)
        if need_full:
            logp = logits - log_z
            p = logp.exp()
            if 'entropy' in self.targets:
                views['entropy'] = -(p*logp).sum(-1, keepdim=True)
        for name, temperature in [('temperature_half', .5), ('temperature_two', 2.)]:
            if name in self.targets:
                z = logits / temperature
                scaled_top = (z.index_select(1, self.top) - z.logsumexp(-1, keepdim=True)).exp()
                views[name] = remainder(scaled_top, 32)
        # The measured token-game path only transfers the requested columns once.
        packed = torch.cat(list(views.values()), dim=1).cpu().numpy()
        ends = np.cumsum([value.shape[1] for value in views.values()])
        arrays = dict(zip(views, np.split(packed, ends[:-1], axis=1)))
        arrays['choice_probability'] = arrays['choice_probability'].astype(np.float64)
        if 'choice_shift' in self.targets:
            arrays['choice_shift'] = arrays['choice_probability'] + .125
        if not all(np.isfinite(array).all() for array in arrays.values()):
            raise FloatingPointError('Nonfinite next-token scores')
        return arrays, p.cpu().numpy() if full else None

    def evaluate(self, target, rows):
        keys = [self.key(row) for row in rows]
        full = target == 'full_probability'
        cache = self.full_cache if full else self.cache
        missing = {}
        answer = [None] * len(keys)
        for i, key in enumerate(keys):
            value = cache.get(key)
            if value is None:
                missing.setdefault(key, []).append(i)
            else:
                cache.move_to_end(key)
                answer[i] = value if full else value[target]
                self.hits += 1
        if missing:
            batch = np.asarray(rows)[[ix[0] for ix in missing.values()]]
            views, predictions = self._views(self.model.logits(batch), full)
            for j, (key, locations) in enumerate(missing.items()):
                view = {name: value[j].copy() for name, value in views.items()}
                self.cache[key] = view
                self.cache.move_to_end(key)
                if full:
                    result = predictions[j].copy()
                    self.full_cache[key] = result
                    self.full_cache.move_to_end(key)
                else:
                    result = view[target]
                for i in locations:
                    answer[i] = result
            while len(self.cache) > self.cache_entries:
                self.cache.popitem(last=False)
            while len(self.full_cache) > self.full_capacity:
                self.full_cache.popitem(last=False)
        return np.stack(answer)

    def counters(self):
        return self.model.counters() | {'cache_hits': self.hits}

"""Original Interpreto 0.5.2 Sobol, on the raw next-token classification function.

The upstream public Sobol explainer owns the tokenizer setup, perturbations,
inference batching, softmax, and aggregation. A model adapter presents passage
token IDs as inputs and the full next-token logits as class logits. This keeps
the other prompt positions fixed and preserves the exact integer target ID.
Run in a separate worker: upstream setup can resize the model's embeddings.
"""
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from time import perf_counter
from types import ModuleType, SimpleNamespace
import sys

import numpy as np
import torch
import transformers
from transformers import BatchEncoding

from compare_game import DonorGame
from compare_interpreto import VERSION, WHEEL_SHA256, prepare_interpreto
from model import NextTokenModel
from run import read_json, save_json, seed_for
from scaling_eval import audit_explanation, audit_span, rank_evidence


@contextmanager
def upstream_sobol(wheel):
    """Load verified upstream attribution sources without importing the optional lens stack."""
    # Interpreto's top-level imports eagerly load unrelated NNsight and visualizers.
    # The generation/classification path only uses concepts.base in type annotations.
    prefix = 'interpreto'
    saved = {k: v for k, v in sys.modules.items() if k == prefix or k.startswith(prefix+'.')}
    for key in saved:
        del sys.modules[key]
    legacy = 'transformers.tokenization_utils'
    restore_legacy = legacy not in sys.modules
    try:
        for name in ('interpreto', 'interpreto.commons', 'interpreto.concepts',
                     'interpreto.attributions', 'interpreto.attributions.methods',
                     'interpreto.attributions.aggregations', 'interpreto.attributions.perturbations',
                     'interpreto.attributions.inference_wrappers'):
            module = ModuleType(name)
            module.__path__ = [str(wheel)+'/'+name.replace('.', '/')]
            sys.modules[name] = module
        if restore_legacy:
            # Transformers 5 exposes this tokenizer base from its top-level namespace.
            alias = ModuleType(legacy)
            alias.PreTrainedTokenizer = transformers.PreTrainedTokenizer
            sys.modules[legacy] = alias
        concept_types = ModuleType('interpreto.concepts.base')
        concept_types.ModelForInputsToConcepts = type('ModelForInputsToConcepts', (), {})
        sys.modules[concept_types.__name__] = concept_types
        from interpreto.commons.granularity import Granularity
        sys.modules['interpreto.commons'].Granularity = Granularity
        from interpreto.attributions.methods.sobol_attribution import InferenceModes, Sobol
        yield Sobol, Granularity, InferenceModes
    finally:
        for k in list(sys.modules):
            if k == prefix or k.startswith(prefix+'.'):
                del sys.modules[k]
        sys.modules.update(saved)
        if restore_legacy:
            sys.modules.pop(legacy, None)


class NextTokenForSequenceClassification(torch.nn.Module):
    """Expose the LM's last-position vocabulary via Interpreto's classification adapter."""

    def __init__(self, lm):
        super().__init__()
        self.lm = lm
        self.config = lm.config
        self.generation_config = lm.generation_config
        self.rows = self.batches = self.tokens = 0

    @property
    def device(self):
        return self.lm.device

    def resize_token_embeddings(self, size):
        return self.lm.resize_token_embeddings(size)

    def configure(self, raw_ids, positions, bos):
        prefix = [] if bos is None else [bos]
        self.template = torch.tensor(prefix+list(raw_ids), device=self.device)
        self.positions = torch.as_tensor(np.asarray(positions)+len(prefix), device=self.device)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        # Native token substitutions have fixed length. The only batched positions
        # exposed to the explainer are the passage positions in the original prompt.
        inputs = self.template.expand(len(input_ids), -1).clone()
        inputs[:, self.positions] = input_ids.to(device=self.device, dtype=torch.long)
        logits = self.lm(input_ids=inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        self.rows += len(inputs)
        self.batches += 1
        self.tokens += inputs.numel()
        return SimpleNamespace(logits=logits)


def _sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()


def _removal_game(model, ids, positions, replacement, target, batch):
    native = np.array(ids)[None]
    donor = native.copy()
    donor[:,positions] = replacement
    @torch.inference_mode()
    def evaluate(rows):
        probs = []
        for start in range(0,len(rows),batch):
            passage = torch.as_tensor(rows[start:start+batch, positions])
            probs.append(model(input_ids=passage).logits.softmax(-1)[:,target].cpu().numpy())
        return np.concatenate(probs)[:,None]
    return DonorGame(donor,native,[(p,) for p in positions],evaluate)


def _timed_native(method, inputs, target, device):
    """Run the public explainer, then replay its design and aggregation on those exact scores."""
    aggregate, wrapper = method.aggregator, method.inference_wrapper
    observation = []
    def capture(scores, masks):
        observation.append((scores, masks))
        return aggregate(scores, masks)
    class Replay:
        gradients, mode, device = wrapper.gradients, wrapper.mode, wrapper.device
        def __call__(self, perturbed, targets):
            for example, ids in zip(perturbed, targets, strict=True):
                if len(example['input_ids']) != len(observation[0][0]) or ids.tolist() != [target]:
                    raise ValueError('Native replay design or target changed')
                yield observation[0][0]
    def verify(scores, masks):
        if not torch.equal(masks, observation[0][1]):
            raise ValueError('Native replay regenerated different Sobol masks')
        return aggregate(scores, masks)
    try:
        method.aggregator = capture
        _sync(device)
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        with torch.inference_mode():
            result = method(inputs, targets=target)[0]
        _sync(device)
        elapsed = perf_counter()-start
        peak = torch.cuda.max_memory_allocated() if device == 'cuda' else None
        method.aggregator, method.inference_wrapper = verify, Replay()
        start = perf_counter()
        with torch.inference_mode():
            replay = method(inputs, targets=target)[0]
        _sync(device)
        replay_seconds = perf_counter()-start
        torch.testing.assert_close(result.attributions, replay.attributions, atol=0,rtol=0)
        return result, elapsed, replay_seconds, peak
    finally:
        method.aggregator, method.inference_wrapper = aggregate, wrapper


def run_native(weights, spec, device, dtype_name, cases, case_dir, batch, samples, seed):
    pending = [Path(case_dir)/case['id'] for case in cases
               if not (Path(case_dir)/case['id']/'native_interpreto.json').is_file()]
    if not pending:
        return
    if samples < 2 or samples & (samples-1):
        raise ValueError('Interpreto base sample count must be a power of two greater than one')
    wheel = prepare_interpreto()
    torch.manual_seed(seed)
    runner = NextTokenModel(weights, device, dtype_name, spec)
    tokenizer = runner.tokenizer
    model = NextTokenForSequenceClassification(runner.model)
    original_vocab = model.lm.get_output_embeddings().weight.shape[0]
    original_tokenizer_size = len(tokenizer)
    unmodified = {}
    for directory in pending:
        native = read_json(directory/'native.json')
        logits = runner.logits(np.array(native['input_ids'])[None])[0]
        top = int(native['top_ids'][0])
        unmodified[directory] = (float(logits.softmax(-1)[top]), int(logits.argmax()))
    with upstream_sobol(wheel) as (Sobol, Granularity, InferenceModes):
        setup = perf_counter()
        methods = {name: Sobol(model, tokenizer, batch_size=batch, granularity=Granularity.ALL_TOKENS,
                               inference_mode=InferenceModes.SOFTMAX, n_token_perturbations=samples,
                               sobol_indices_order=getattr(Sobol.sobol_indices_orders, name.upper()+'_ORDER'),
                               device=torch.device(device)) for name in ('first','total')}
        _sync(device)
        setup_seconds = perf_counter()-setup
        for directory in pending:
            case_start = perf_counter()
            native = read_json(directory/'native.json')
            positions = native['passage_positions']
            ids = native['input_ids']
            target = int(native['top_ids'][0])
            model.configure(ids, positions, runner.bos_token_id)
            passage = torch.as_tensor([ids[i] for i in positions], dtype=torch.long)[None]
            inputs = BatchEncoding(dict(input_ids=passage, attention_mask=torch.ones_like(passage)))
            with torch.inference_mode():
                intact = model(input_ids=passage).logits[0].softmax(-1)
            if target >= len(intact):
                raise ValueError(f'Native token {target} unavailable after upstream vocabulary resize')
            record = dict(case_id=native['case_id'], method='interpreto_native', status='ok', d=len(positions),
                          d_prime=len(positions), L=int(native['L']), target_id=target, base_samples=samples,
                          passage_positions=positions, package_version=VERSION, wheel_sha256=WHEEL_SHA256,
                          replacement_token_id=methods['first'].perturbator.replace_token_id,
                          original_vocab=original_vocab, effective_vocab=len(intact),
                          original_tokenizer_size=original_tokenizer_size, effective_tokenizer_size=len(tokenizer),
                          study_focus_probability=native['unrestricted_top1_probability'],
                          original_focus_probability=unmodified[directory][0], original_winner=unmodified[directory][1],
                          effective_focus_probability=float(intact[target]), effective_winner=int(intact.argmax()),
                          setup_seconds=setup_seconds, model_interface='fixed_scaffold_next_token_classifier',
                          indices={}, evidence={}, audit={}, span_removal={}, timings={})
            selected_seed = seed_for(seed, native['case_id'], 'native-sobol') % (2**32)
            record['design_seed'] = selected_seed
            removal_game = _removal_game(model,ids,positions,record['replacement_token_id'],target,batch)
            for name, method in methods.items():
                # Upstream accepts a sampler class; bind only its scramble seed.
                method.perturbator.sampler_class = partial(Sobol.samplers.SOBOL.value, seed=selected_seed)
                initial = model.rows, model.batches, model.tokens
                result, elapsed, replay, peak = _timed_native(method, inputs, target, device)
                scores = result.attributions.detach().cpu().double().numpy().reshape(-1)
                if len(scores) != len(positions) or not np.isfinite(scores).all():
                    raise ValueError('Original Sobol attributions must be finite and align with the passage tokens')
                record['timings'][name] = dict(seconds=elapsed, replay_design_aggregation_seconds=replay,
                                               peak_cuda_allocated_bytes=peak, model_rows=model.rows-initial[0],
                                               model_batches=model.batches-initial[1], model_tokens=model.tokens-initial[2])
                record['indices'][name] = scores.tolist()
                record['evidence'][name] = rank_evidence([[i] for i in positions], scores, positions,
                                                         native['evidence_positions'])
                record['audit'][name] = audit_explanation(removal_game, removal_game.groups,scores,selected_seed)
                record['span_removal'][name] = audit_span(removal_game, removal_game.groups,scores,selected_seed)
            record['runtime_seconds'] = sum(v['seconds'] for v in record['timings'].values())
            record['case_wall_seconds'] = perf_counter()-case_start
            save_json(directory/'native_interpreto.json', record)

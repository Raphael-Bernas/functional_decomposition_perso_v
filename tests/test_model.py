from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import (Gemma4AudioConfig, Gemma4AudioModel, Gemma4Config,
                          Gemma4ForConditionalGeneration, Gemma4TextConfig,
                          LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast)

import model as inference


@pytest.mark.parametrize('model_type', ('gemma4', 'llama'))
def test_local_text_checkpoints_use_final_position_logits(tmp_path, monkeypatch, model_type):
    vocab_size = 144
    dimensions = dict(vocab_size=vocab_size, hidden_size=16, intermediate_size=24,
                      num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=32, pad_token_id=0, eos_token_id=1, bos_token_id=2)
    if model_type == 'gemma4':
        text = Gemma4TextConfig(
            **dimensions, head_dim=8, global_head_dim=8, hidden_size_per_layer_input=4,
            vocab_size_per_layer_input=vocab_size, num_kv_shared_layers=1, final_logit_softcapping=30.,
            layer_types=['full_attention', 'sliding_attention', 'sliding_attention'],
        )
        audio = Gemma4AudioConfig(hidden_size=16, output_proj_dims=16, num_hidden_layers=1,
                                  num_attention_heads=2, subsampling_conv_channels=[8, 8])
        audio._attn_implementation = 'eager'
        monkeypatch.setattr(Gemma4AudioModel, '_supports_sdpa', False)
        checkpoint = Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, audio_config=audio))
    else:
        checkpoint = LlamaForCausalLM(LlamaConfig(**dimensions))
    checkpoint.save_pretrained(tmp_path)
    tokens = {f'word{i}': i for i in range(vocab_size)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(tokens, unk_token='word0')),
        unk_token='word0', pad_token='word0', eos_token='word1', bos_token='word2',
    )
    tokenizer.save_pretrained(tmp_path)

    runner = inference.NextTokenModel(tmp_path, 'cpu', 'auto', SimpleNamespace(model_type=model_type))
    rows = np.array([[3, 4, 5], [3, 6, 5]])
    logits = runner.logits(rows)
    prefixed = np.column_stack((np.full(len(rows), 2), rows))
    with torch.inference_mode():
        all_logits = runner.model(input_ids=torch.tensor(prefixed), use_cache=False).logits
    assert logits.shape == (2, vocab_size)
    assert logits.dtype == runner.dtype == torch.float32
    assert runner.tokenizer.is_fast
    assert runner.bos_token_id == 2
    if model_type == 'gemma4':
        assert runner.model.config.audio_config._attn_implementation == 'eager'
        assert runner.model.config.text_config._attn_implementation == 'sdpa'
    assert runner.counters()['model_rows'] == 2
    torch.testing.assert_close(logits, all_logits[:, -1])

    hidden = rows.copy()
    hidden[:, 1] = -2-hidden[:, 1]
    with torch.inference_mode():
        ids = torch.tensor(prefixed)
        mask = torch.ones_like(ids)
        mask[:, 2] = 0  # one BOS before the prompt
        expected = runner.model(input_ids=ids, attention_mask=mask,
                                position_ids=torch.arange(ids.shape[1]).expand_as(ids), use_cache=False).logits[:, -1]
    blocked = runner.logits(hidden)
    torch.testing.assert_close(blocked, expected)
    torch.testing.assert_close(blocked[0], blocked[1])  # the only differing token is hidden

    targets = ('top5_other', 'full_probability')
    oracle = inference.PromptOracle(runner, rows[0], [8, 9], 1, targets=targets)
    top, full = [oracle.evaluate(target, rows) for target in targets]
    assert top.shape == (2, 6)
    assert full.shape == (2, vocab_size)
    np.testing.assert_allclose(full.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(top[:, :5], full[:, oracle.top_ids[:5]], atol=1e-6)


def test_auto_dtype_respects_model_and_hardware(monkeypatch):
    gemma = SimpleNamespace(model_type='gemma4')
    llama = SimpleNamespace(model_type='llama')
    monkeypatch.setattr(inference, 'get_device', lambda name: name)
    monkeypatch.setattr(inference, '_mps_supports_bfloat16', lambda: False)
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda *, including_emulation: False)
    assert inference.resolve_execution('cpu', 'auto', gemma) == ('cpu', torch.float32)
    assert inference.resolve_execution('cpu', 'float16', gemma) == ('cpu', torch.float16)
    assert inference.resolve_execution('mps', 'auto', None) == ('mps', torch.float16)
    assert inference.resolve_execution('mps', 'auto', gemma) == ('mps', torch.float32)
    assert inference.resolve_execution('cuda', 'auto', gemma) == ('cuda', torch.float32)
    assert inference.resolve_execution('cuda', 'auto', llama) == ('cuda', torch.float16)
    monkeypatch.setattr(inference, '_mps_supports_bfloat16', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda *, including_emulation: not including_emulation)
    assert inference.resolve_execution('mps', 'auto', gemma) == ('mps', torch.bfloat16)
    assert inference.resolve_execution('cuda', 'auto', gemma) == ('cuda', torch.bfloat16)
    assert inference.resolve_execution('cuda', 'auto', llama) == ('cuda', torch.bfloat16)

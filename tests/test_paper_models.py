import json

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models as tokenizers
from transformers import (PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration,
                          Qwen3_5TextConfig, Qwen3_5VisionConfig)

import assets
from model import NextTokenModel, PromptOracle
from models import MODELS, PAPER_MODELS, get_model


def test_paper_checkpoints_resolve_by_identity_and_revision(tmp_path, monkeypatch):
    assert set(MODELS) == {'llama', 'gemma', 'qwen'}
    assert [get_model(k).hub_id for k in PAPER_MODELS] == [
        'Qwen/Qwen3.5-2B', 'meta-llama/Llama-3.2-1B-Instruct', 'google/gemma-4-E2B',
    ]
    for key in ('qwen', 'gemma', *PAPER_MODELS):
        spec = get_model(key)
        assert get_model(spec.hub_id) == spec
        folder = tmp_path / 'models' / (key + '-download')
        folder.mkdir(parents=True)
        (folder / 'revision.json').write_text(json.dumps(spec.manifest()))
    for key in ('qwen', 'gemma', *PAPER_MODELS):
        assert assets.checkpoint_path(tmp_path, key).name == key + '-download'
    # A model of the right family but at another revision must never satisfy a requested pin.
    spec = get_model('gemma-base')
    (tmp_path / 'models' / 'gemma-base-download' / 'revision.json').write_text(
        json.dumps({**spec.manifest(), 'revision': 'other-revision'}))
    with pytest.raises(FileNotFoundError, match='google/gemma-4-E2B'):
        assets.checkpoint_path(tmp_path, 'gemma-base')
    downloads = []
    monkeypatch.setattr(assets, 'prepare_model', lambda path, spec: downloads.append((path, spec)))
    dest = assets.checkpoint_path(tmp_path, 'gemma-base', download=True)
    assert downloads == [(tmp_path / 'models' / 'gemma-base', spec)]
    assert dest == downloads[0][0]


def test_qwen_hybrid_text_path_uses_intact_top_ids(tmp_path):
    vocab_size = 144
    text = Qwen3_5TextConfig(
        vocab_size=vocab_size, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=32,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
        layer_types=['linear_attention', 'full_attention'],
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000., 'mrope_section': [1, 1, 2]},
    )
    vision = Qwen3_5VisionConfig(depth=1, hidden_size=16, out_hidden_size=16,
                                 intermediate_size=32, num_heads=2, num_position_embeddings=16)
    Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text, vision_config=vision)).save_pretrained(tmp_path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(tokenizers.WordLevel({f'w{i}': i for i in range(vocab_size)}, unk_token='w0')),
        unk_token='w0', eos_token='w1', pad_token='w0',
    )
    tokenizer.save_pretrained(tmp_path)
    model = NextTokenModel(tmp_path, 'cpu', 'auto', get_model('qwen2b'))
    rows = np.array([[3, 4, 5], [3, 6, 5]])
    assert model.bos_token_id is None
    with torch.inference_mode():
        expected = model.model(input_ids=torch.tensor(rows), use_cache=False).logits[:, -1]
    torch.testing.assert_close(model.logits(rows), expected)
    hidden = rows.copy()
    hidden[:, 1] = -2-hidden[:, 1]
    with torch.inference_mode():
        ids = torch.tensor(rows)
        mask = torch.ones_like(ids)
        mask[:, 1] = 0
        direct = model.model(input_ids=ids, attention_mask=mask,
                             position_ids=torch.arange(ids.shape[1]).expand_as(ids), use_cache=False).logits[:, -1]
    blocked = model.logits(hidden)
    torch.testing.assert_close(blocked, direct)
    torch.testing.assert_close(blocked[0], blocked[1])
    oracle = PromptOracle(model, rows[0], [8, 9], 0, targets=('top128_other',))
    values = oracle.evaluate('top128_other', rows)
    full = expected.softmax(dim=-1).numpy()
    np.testing.assert_allclose(values[:, :128], full[:, oracle.top_ids], atol=1e-6)
    np.testing.assert_allclose(values[:, -1], 1 - full[:, oracle.top_ids].sum(axis=1), atol=1e-6)

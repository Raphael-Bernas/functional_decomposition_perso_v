import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import (Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig,
                          LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast)

import scaling_native as native
from run import read_json, save_json


def small_checkpoint(family='llama'):
    torch.manual_seed(19)
    sizes = dict(vocab_size=16, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                 num_attention_heads=2, num_key_value_heads=1, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    if family == 'gemma':
        text = Gemma4TextConfig(**sizes, head_dim=8, global_head_dim=8,
                                hidden_size_per_layer_input=4, vocab_size_per_layer_input=16,
                                num_kv_shared_layers=0, layer_types=['full_attention'])
        lm = Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, audio_config=None,
                                                        vision_config=None)).eval()
    else:
        lm = LlamaForCausalLM(LlamaConfig(**sizes)).eval()
    vocab = {f'w{i}':i for i in range(16)}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token='w0')),
                                 unk_token='w0', bos_token='w1', eos_token='w2', pad_token='w0')
    return lm, tok


def test_fixed_scaffold_inserts_raw_passage_ids_without_retokenizing():
    lm, _ = small_checkpoint()
    adapter = native.NextTokenForSequenceClassification(lm)
    adapter.configure([3,5,8,7,9], [1,3], bos=1)
    with torch.inference_mode():
        actual = adapter(torch.tensor([[5,7],[6,11]])).logits
        expected = lm(input_ids=torch.tensor([[1,3,5,8,7,9],[1,3,6,8,11,9]]),
                      use_cache=False, logits_to_keep=1).logits[:, -1]
    torch.testing.assert_close(actual, expected)
    assert adapter.rows == 2 and adapter.tokens == 12


@pytest.mark.skipif(not os.environ.get('INTERPRETO_WHEEL'), reason='Requires the official offline Interpreto wheel')
@pytest.mark.parametrize('family', ['llama', 'gemma'])
def test_original_sobol_two_orders_same_design_and_isolated_resize(tmp_path, monkeypatch, family):
    lm, tokenizer = small_checkpoint(family)
    def direct(rows):
        with torch.inference_mode():
            return lm(input_ids=torch.as_tensor(np.pad(rows,((0,0),(1,0)),constant_values=1)),
                      use_cache=False, logits_to_keep=1).logits[:,-1]
    monkeypatch.setattr(native, 'NextTokenModel',
                        lambda *a: SimpleNamespace(model=lm, logits=direct, tokenizer=tokenizer, bos_token_id=1))
    f = tmp_path/'sample'/'native.json'
    save_json(f,dict(case_id='sample', input_ids=[4,5,6,7], passage_positions=[0,2,3], evidence_positions=[2],
                     L=5, top_ids=[8], unrestricted_top1_probability=.07))
    def run():
        native.run_native(None,None,'cpu','float32',[{'id':'sample'}],tmp_path,4,8,315)
    run()
    path=f.with_name('native_interpreto.json')
    result = read_json(path)
    assert result['original_vocab'] == 16 and result['effective_vocab'] == 17
    assert result['replacement_token_id'] == 16
    for kind in ('first','total'):
        assert result['timings'][kind]['model_rows'] == 8*(3+2)
        assert result['timings'][kind]['model_tokens'] == 8*(3+2)*5
        assert np.isfinite(result['indices'][kind]).all()
        assert len(result['indices'][kind])==3 and result['evidence'][kind]['evidence_tokens']==1
    original = path.read_bytes()
    run()
    assert path.read_bytes() == original

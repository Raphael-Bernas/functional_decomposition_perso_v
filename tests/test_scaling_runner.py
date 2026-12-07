from types import SimpleNamespace
import numpy as np
import pytest
import torch

from scaling import case_oracle


class SmallModel:
    device = 'cpu'
    vocab = 132
    tokenizer = SimpleNamespace(decode=lambda token: str(token))

    def __init__(self):
        self.flip = False

    def logits(self, rows):
        logits = torch.arange(self.vocab, dtype=torch.float32)
        if self.flip:
            logits = logits.flip((0,))
        return logits[None,:].expand(len(rows),-1)


def test_resume_case_freezes_coordinates_and_preserves_original_prediction(tmp_path):
    model=SmallModel()
    case=dict(id='one',task='test',passage_id='p',text='x',mutable_span=[0,1],
              evidence_spans=[],correct=1)
    prepared=SimpleNamespace(ids=np.array([5,6,7]))
    oracle=case_oracle(tmp_path,case,prepared,{'d':3,'L':3},model,(3,4))
    before=(tmp_path/'native.json').read_bytes()
    model.flip=True
    resumed=case_oracle(tmp_path,case,prepared,{'d':3,'L':3},model,(3,4))
    assert resumed.top_ids==oracle.top_ids
    assert resumed.native['unrestricted_prediction']==oracle.native['unrestricted_prediction']
    assert (tmp_path/'native.json').read_bytes()==before
    with pytest.raises(ValueError,match='tokenization'):
        case_oracle(tmp_path,case,SimpleNamespace(ids=np.array([6,7,8])),{},model,(3,4))

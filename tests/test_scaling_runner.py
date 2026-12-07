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


@pytest.mark.parametrize('decision, pilot_exit', [('ready',0),('minimum_exceeds_limit',0),('ready',1)])
def test_gemma_handoff_requires_success_and_ready_workload(tmp_path,monkeypatch,decision,pilot_exit):
    import json
    import start_gemma_scaling as launch
    saved=tmp_path/'runs'/launch.VERSION/'workload.json'
    saved.parent.mkdir(parents=True)
    saved.write_text(json.dumps(dict(status=decision,estimated_study_hours=22)))
    calls=[]
    def fake_run(command):
        calls.append(command)
        return SimpleNamespace(returncode=pilot_exit if command[-1]=='pilot' else 0)
    monkeypatch.setattr(launch.subprocess,'run',fake_run)
    args=['--work-dir',str(tmp_path),'--batch-size','8']
    if decision=='ready':
        assert launch.main(args)==pilot_exit
    else:
        with pytest.raises(SystemExit,match=decision):
            launch.main(args)
    assert [c[-1] for c in calls]==(['pilot','scaling'] if pilot_exit==0 and decision=='ready' else ['pilot'])
    assert all(c[3:-1]==['gemma','--device','cuda','--work-dir',str(tmp_path),'--batch-size','8','--profile']
               for c in calls)

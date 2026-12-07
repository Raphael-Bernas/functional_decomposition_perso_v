import tempfile
import unittest
from pathlib import Path
import numpy as np

from compare_game import DonorGame
from run import save_json
from scaling_eval import (FitLimit, RowOracle, audit_span, batch_precision, bits, evaluate_prediction,
                          probes, rank_evidence)
from scaling_plan import freeze, measured_specs


class Oracle:
    def __init__(self):
        self.cache={}
        self.rows=self.batches=0

    def counters(self):
        return dict(model_rows=self.rows,model_forwards=self.batches,model_seconds=0.)

    def evaluate(self,target,points):
        self.rows+=len(points)
        self.batches+=1
        return points[:, :1].astype(float)


class ScalingEvaluationTests(unittest.TestCase):
    def test_wide_probes_and_endpoints(self):
        masks=probes(128,24,43)
        self.assertEqual(len(set(masks)),24)
        self.assertTrue(any(x.bit_length()==128 for x in masks))
        self.assertEqual(probes(128,24,43),masks)
        self.assertFalse(any(x in (0,(1<<128)-1) for x in masks))
        b=bits([1<<63,1<<64,1<<127],128)
        self.assertEqual(b.argmax(1).tolist(),[63,64,127])
        self.assertEqual(probes(2,24,0),[1,2])

    def test_fit_budget_and_exact_offline_replay(self):
        oracle=Oracle()
        meter=RowOracle(oracle,2,3)
        rows=np.array([[2],[1],[2],[3]])
        live=meter(rows)
        np.testing.assert_array_equal(live,meter(rows[::-1])[::-1])
        self.assertEqual(meter.cost(128)['model_tokens'],384)
        self.assertEqual(oracle.batches,2)
        replay=RowOracle(oracle,2,3,replay=meter.table)
        np.testing.assert_array_equal(live,replay(rows))
        self.assertEqual(replay.cost(128)['model_rows'],0)
        with self.assertRaises(FitLimit): meter(np.array([[4]]))
        with self.assertRaisesRegex(RuntimeError,'absent'):
            RowOracle(oracle,2,3,replay=meter.table)(np.array([[4]]))

    def test_batch_precision_compares_identical_rows_and_bypasses_cache(self):
        class Rounded(Oracle):
            def evaluate(self,target,points):
                assert target=='top128_other' and not self.cache
                self.cache['used']=True
                return np.repeat(points[:,:1],129,axis=1) + (0.01 if len(points)>1 else 0.)
        oracle=Rounded()
        stats=batch_precision(oracle,np.array([[4],[3],[4],[2]]),16)
        self.assertEqual((stats['batch_rows'],stats['singleton_rows']),(3,3))
        self.assertAlmostEqual(stats['max_abs_probability_delta'],.01)
        self.assertEqual(stats['repeat_batch_max_abs_delta'],0)
        self.assertEqual(oracle.cache,{})

    def test_tied_evidence_and_equal_length_controls(self):
        groups=[[i] for i in range(6)]
        self.assertEqual(rank_evidence(groups,[0]*6,range(6),[0,1])['average_precision'],1/3)
        self.assertEqual(rank_evidence(groups,[2,2,0,0,0,0],range(6),[0,1])['average_precision'],1.)
        game=DonorGame(np.zeros((1,6),int),np.ones((1,6),int),groups,lambda x: x[:,:3].sum(1)[:,None])
        v=audit_span(game,groups,[1,1,1,0,0,0],89)
        self.assertEqual(v['highlight_positions'],[0,1,2])
        self.assertGreater(v['removal_delta'],v['random_removal_delta'])

    def test_correctness_is_recipient_conditioned(self):
        y=np.zeros((4,3,129))
        for i in range(4):
            y[i,:,0]=(1+i)/10
            y[i,:,-1]=1-y[i,:,0]
        p=y.copy()
        p[:,2,:]=y[0,2,:]
        stats=evaluate_prediction(y,y,p,np.array([False,True,False]))
        self.assertEqual(stats['edited_correct']['scores']['r2'],1.)
        self.assertLess(stats['edited_wrong']['scores']['r2'],1.)
        # Perturb just the original recipient, independently of the two edited recipients.
        original_bad=p.copy()
        original_bad[:,0]=y[0,0]
        changed=evaluate_prediction(y,y,original_bad,np.array([False,True,False]))
        self.assertEqual(stats['fresh']['r2'],changed['fresh']['r2'])
        self.assertEqual(stats['original_fresh']['r2'],1.)
        self.assertLess(changed['original_fit']['r2'],0.)
        self.assertIsNone(changed['original_endpoint']['r2'])
        self.assertAlmostEqual(changed['original_endpoint']['total_variation'],.3)

    def test_shared_schedule_freezes_and_rejects_over_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            cases=[]
            for b in (8,128):
                for split in ('evaluation','calibration'):
                    c=dict(id=f'{b}_{split}',passage_id=f'p{b}_{split}',task='test',target_d=b,
                           split=split, geometry={'gemma':{'d':b},'llama':{'d':b},'qwen':{'d':b}})
                    cases.append(c)
                    if split=='calibration':
                        d=directory/'cases'/c['id']
                        save_json(d/'native_interpreto.json',dict(status='ok',runtime_seconds=5))
                        for spec in measured_specs(c):
                            save_json(d/'--'.join(spec)/'wall.json',dict(wall_seconds=10))
                        if b==128:
                            stress=d/'all--mask--position--standard'
                            save_json(stress/'condition.json',dict(status='ok',d=128,d_prime=128))
                            for method in ('lattice','spex'):
                                for r in range(1,6):
                                    save_json(stress/f'{method}-{r}.json',dict(method=method,order=r,
                                              status='FitExpired',cost={'model_rows':8},seconds=5))
            m=dict(cases=cases,tokenizer_names=['gemma','qwen','llama'])
            f=freeze(m,directory,200)
            self.assertEqual(f['status'],'ready')
            self.assertEqual({j['target_d'] for j in f['cases']},{8,128})
            self.assertEqual(freeze(m,directory,72*3600)['status'],'minimum_exceeds_limit')

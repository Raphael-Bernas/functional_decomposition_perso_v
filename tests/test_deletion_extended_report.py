import json
from pathlib import Path

import pandas as pd
import pytest

from deletion_extended_report import FRACTIONS, PRIMARY, report_extended
from frontier_store import save


def fixture_case(root, case, scores, *, excluded=None, d=8, kind="whole_span"):
    folder = root/"cases"/case
    save(folder/"done.json", {"seconds":1.5})
    budgets = [n*(1<<d)//16 for n in FRACTIONS]
    for seed, base in enumerate(scores):
        out = dict(case=case, d=d, replicate=seed, truth_sha256="same", include_proxy=True, budgets=budgets,
                   truth={"variance_share_by_order":{"1":1.}}, fits=[], targets=[], displays=[], status="ok")
        if seed == excluded:
            out.update(status="excluded", reason="flat validation")
        else:
            for m in PRIMARY | {"proxyshap"}:
                for b in budgets:
                    score = base if m == "centered" else .91
                    common = dict(method=m,budget=b,budget_fraction=b/(1<<d),case=case,replicate=seed,d=d)
                    out["fits"].append(dict(**common,audit_r2=score,queries=b-1 if m=="centered" else b,
                                            nonzero=2,nonzero_at_1e_9=2,order=2,local_tv=.1,top3_order2=1.,
                                            top3_order3=None,common_unseen_n=3,common_unseen_mass=.4,
                                            common_unseen_r2=score if seed==0 else None,uniform_r2=score,
                                            audit_r2_p65=score, audit_r2_p90=score))
                    if b in ((1<<d)//2,7*(1<<d)//8):
                        for basis in ("removed","product"):
                            out["targets"].append(dict(**common,basis=basis,target=.9,first_passing_terms=2 if score>=.9 else None))
                            for cap in (8,16,32):
                                out["displays"].append(dict(**common,basis=basis,cap=cap,used=2,score=score))
        save(folder/f"seed-{seed}"/"result.json",out)
    return dict(id=case,d=d,span_kind=kind,task="synthetic")


def test_two_seeds_one_passage_by_geometry_and_completion(tmp_path):
    a=fixture_case(tmp_path,"a",(.85,.95))
    b=fixture_case(tmp_path,"b",(.95,.95))
    c=fixture_case(tmp_path,"c",(.20,.30),kind="window_in_context",d=9)
    e=fixture_case(tmp_path,"excluded",(.20,.30),excluded=0)
    yet=dict(a,id="unstarted")
    partial = dict(a,id="partial")
    save(tmp_path/"cases/partial/seed-0/result.json", {})
    save(tmp_path/"queue.json",dict(cases=[a,b,c,e,yet,partial], sha256="test"))
    report = report_extended(tmp_path)
    counts=json.loads((report/"counts.json").read_text())
    assert [counts[k] for k in ("committed_passages","jointly_scored_passages","excluded_passages","excluded_seed_fits","partial_passages","remaining_unstarted")] == [4,3,1,1,1,1]
    fits=pd.read_csv(report/"reconstruction_and_resources.csv").query('method=="centered" and budget==128 and d==8').iloc[0]
    assert fits.passages == 2 and fits.mean_r2==pytest.approx(.925)
    assert fits.sd_r2 == pytest.approx((.05**2/2)**.5) and fits.common_unseen_defined==0
    assert fits.mean_exact_top3_pairs == 1 and fits.triple_rank_defined==0
    cost=pd.read_csv(report/"cost_to_90.csv").query('method=="centered" and d==8').iloc[0]
    assert cost.passages_either_seed_reached==2 and cost.passages_both_seeds_reached==1 and cost.median_cost_when_both_seeds_reached==63
    paired=pd.read_csv(report/"paired_cost_to_90.csv").query('method=="kernel" and d==8').iloc[0]
    assert paired.lattice_fewer==1 and paired.only_other_reached==1
    raw=pd.read_csv(report/"seed_fits.csv")
    assert len(raw)==(3*2+1)*7*8 and len(raw[raw.in_joint_comparison])==3*2*7*8
    assert len(pd.read_csv(report/"common_basis_display_curves.csv"))==2*7*2*2*3
    # Incomplete committed data cannot replace an already published report.
    p=tmp_path/"cases/b/seed-1/result.json"
    j=json.loads(p.read_bytes()); j["fits"].pop(); save(p,j)
    with pytest.raises(ValueError,match="incomplete"):
        report_extended(tmp_path)
    assert json.loads((report/"counts.json").read_text())==counts

"""Construct token-deletion games, deduplicate identical inputs and collect fixed-coordinate outputs."""
from collections import defaultdict
from time import monotonic

import numpy as np

from dataset import choice_token_ids
from frontier_analysis import probes
from frontier_games import _banks, _hash, _NativeAtFixedBatch
from frontier_protocol import SEED, seed_for
from frontier_store import arrays, save
from scaling_data import _positions, formatted_case


def geometry(tokenizer, case):
    enc = tokenizer(case["text"], add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    ids = np.asarray(enc["input_ids"], dtype=np.int32)
    pos = list(_positions(enc["offset_mapping"], case["mutable_span"]))
    if len(pos)!=case["d"]:
        raise ValueError(f"Tokenization changed for {case['id']}")
    cid = int(_hash(SEED, case["id"], "paired_donors")[:16],16)
    anchors,fresh = _banks(ids, pos, {}, None, "deletion", cid)
    rows=[]
    for mask in range(1<<len(pos)):
        deleted = [p for j,p in enumerate(pos) if not mask&(1<<j)]
        rows.append(np.delete(ids,deleted).astype("<i4",copy=False).tobytes())
    keys=list(dict.fromkeys(rows))
    indices={k:i for i,k in enumerate(keys)}
    phys=np.array([indices[r] for r in rows],dtype=np.int32)
    return ids, pos, anchors, fresh, keys, phys


def score(model, case, batch, ids, keys):
    from model import PromptOracle
    fixed = _NativeAtFixedBatch(model, batch)
    choices = choice_token_ids(model.tokenizer,formatted_case(case))
    oracle = PromptOracle(fixed, ids,choices,case["correct"],targets={"top128_other","choice_raw_probability"})
    by_length=defaultdict(list)
    for i,k in enumerate(keys): by_length[len(k)].append(i)
    output=np.empty((len(keys),129), dtype=np.float64)
    answer=np.empty((len(keys),len(choices)),dtype=np.float64)
    def forward(kidx):
        inputs=np.stack([np.frombuffer(keys[i],'<i4') for i in kidx])
        views,_=oracle._views(fixed.logits(inputs),False)
        return views["top128_other"],views["choice_raw_probability"]
    for ix in by_length.values():
        for start in range(0,len(ix),batch):
            chunk=ix[start:start+batch]
            output[chunk],answer[chunk]=forward(chunk)
    # Verify a different arrangement and companions at the same fixed physical shape.
    checkpoints=max(by_length.values(),key=len)
    probes_idx=checkpoints[::max(1,len(checkpoints)//min(4,batch))][:min(4,batch)][::-1]
    measured,_=forward(probes_idx)
    err=np.abs(measured-output[probes_idx])
    if not np.isfinite(output).all() or output.min() < 0 or np.abs(output.sum(axis=1)-1).max()>2e-6:
        raise ValueError("Invalid next-token distribution")
    return output,answer,oracle,dict(batch_size=batch,repetitions=len(probes_idx),max_abs=float(err.max()),
                                     max_tv=float(.5*err.sum(axis=1).max()))


def score_with_available_memory(model, case, batch, ids, keys):
    """Reduce only the padded batch size on CUDA OOM; never change weights or the input game."""
    import gc
    import torch
    failed_sizes = []
    while True:
        try:
            y, answers, oracle, check = score(model, case, batch, ids, keys)
        except torch.OutOfMemoryError:
            if model.device != 'cuda' or batch == 1:
                raise
            failed_sizes.append(batch)
        else:
            if failed_sizes:
                check['cuda_oom_batch_sizes'] = failed_sizes
            return y, answers, oracle, check
        # Leave the exception scope before releasing its tensors.
        gc.collect()
        torch.cuda.empty_cache()
        batch = max(1, batch//2)
        print(f"Retrying {case['id']} at CUDA batch size {batch}", flush=True)


def collect(model, case, out, batch):
    directory=out/"cases"/case["id"]/"deletion"
    target=directory/"truth.npz"
    if target.is_file(): return
    ids,pos,anchors,fresh,keys,phys=geometry(model.tokenizer,case)
    start=monotonic()
    before=model.counters()
    y,answers,oracle,check=score_with_available_memory(model,case,batch,ids,keys)
    if check["max_abs"]>1e-6 or check["max_tv"]>1e-5:
        previous = check
        print(f"Using singleton inference for {case['id']}: {previous}", flush=True)
        y,answers,oracle,check=score(model,case,1,ids,keys)
        if check["max_abs"]>1e-6 or check["max_tv"]>1e-5:
            raise ValueError(f"Singleton numerical test failed: {check}")
        check["fallback_from"]=previous
    masks,_=probes(len(pos),seed_for(SEED,case["id"],"deletion"),complete=True)
    save(directory/"intervention.json",dict(anchors=anchors,positions=pos,baseline=anchors[1],fresh=fresh))
    save(directory.parent/"output_coordinates.json",dict(top_ids=oracle.top_ids,choice_ids=oracle.native["choice_ids"]))
    calls = {key: value-before[key] for key, value in model.counters().items()}
    save(directory/"condition.json",dict(case=case["id"],task=case["task"],d=len(pos),L=len(ids),
             intact_length_with_bos=len(ids)+int(model.bos_token_id is not None),
             passage_id=case["passage_id"],gold=case["gold"],native=oracle.native,device=model.device,
             dtype=str(model.dtype),batch_protocol=check,seconds=monotonic()-start,unique_inputs=len(keys),
             reference_collection_including_padding_and_checks=calls))
    arrays(target,dict(y_local=y[phys],m_local=masks["local"],m_validation=masks["validation"],
         y_validation=y[phys[masks["validation"]]],physical_ids=phys,complete=np.array(True),choice_raw=answers[phys]))

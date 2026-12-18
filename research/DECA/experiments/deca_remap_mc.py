#!/usr/bin/env python3
"""Property-style Monte Carlo check of DECA joint semantic remapping."""
from __future__ import annotations
import json, random
from deca import Contract, Trace, audit_execution

def make_contract(order,signs,offsets):
    return Contract("base","m","rad",tuple(order),tuple(signs[n] for n in order),
      tuple(offsets[n] for n in order),50.,"linear","open_positive",
      {"robot_description":"KNOWN","controller_config":"KNOWN"})

def main(trials=50000,seed=20261218):
    rng=random.Random(seed); failures=0; max_delta=0.
    for _ in range(trials):
        n=rng.randint(2,10); names=[f"j{i}" for i in range(n)]
        oa,ob=names[:],names[:]; rng.shuffle(oa); rng.shuffle(ob)
        sa={k:rng.choice((-1,1)) for k in names}; sb={k:rng.choice((-1,1)) for k in names}
        fa={k:rng.uniform(-1,1) for k in names}; fb={k:rng.uniform(-1,1) for k in names}
        ca,cb=make_contract(oa,sa,fa),make_contract(ob,sb,fb)
        physical=[[rng.uniform(-2,2) for _ in names] for __ in range(5)]
        ix={k:i for i,k in enumerate(names)}
        def encode(order,signs,offsets,row):
            return tuple((row[ix[k]]-offsets[k])*signs[k] for k in order)
        va=tuple(encode(oa,sa,fa,row) for row in physical)
        vb=tuple(encode(ob,sb,fb,row) for row in physical)
        ta=Trace((0.,.02,.04,.06,.08),va,va); tb=Trace((0.,.02,.04,.06,.08),vb,vb)
        result=audit_execution(ca,ta,cb,tb)
        if result["status"]!="EQUIVALENT": failures+=1
        else: max_delta=max(max_delta,result["trace_comparison"]["max_state_delta"],result["trace_comparison"]["max_action_delta"])
    return {"experiment":"randomized_joint_semantic_equivalence","seed":seed,"trials":trials,
      "failures":failures,"max_normalized_abs_delta":max_delta,
      "scope":"randomized contract/trace property check; not robot hardware validation"}

if __name__=="__main__": print(json.dumps(main(),indent=2,sort_keys=True))

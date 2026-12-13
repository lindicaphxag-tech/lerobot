import json,time
import numpy as np
from guard import certify
from capsule import CapsulePair
from scipy.optimize import minimize_scalar
rng=np.random.default_rng(12132026);methods=['world','relative','directional'];rows=[];times={m:0. for m in methods};checks=0;maxviol=0.
for scene in range(180):
    n=int(rng.integers(5,10));L=rng.uniform(.1,.5,n);i=int(rng.integers(1,n-2));j=int(rng.integers(i+2,n));q0=rng.uniform(-1.9,1.9,n);dq=rng.uniform(-1.4,1.4,n)
    if scene%3==0:dq[:i+1]*=8
    p=CapsulePair(L,q0,dq,i,j);ts=np.linspace(0,1,257);ds=np.array([p.distance(t) for t in ts]);mins=[ds[0],ds[-1],ds.min()]
    for k in np.flatnonzero((ds[1:-1]<ds[:-2])&(ds[1:-1]<ds[2:]))+1:
        mins.append(minimize_scalar(p.distance,bounds=(ts[k-1],ts[k+1]),method='bounded').fun)
    ref=min(mins);radius=max(.001,ref+rng.choice([-.005,-.02,.005,.02]));expected='collision' if ref<radius else 'safe';row={'scene':scene,'expected':expected,'ref':ref,'radius':radius}
    for m in methods:
        t=time.perf_counter();s,k=certify(p,radius,m);times[m]+=time.perf_counter()-t
        assert s==expected or s=='unknown',(scene,m,s,expected);row[m]=[s,k]
    rows.append(row)
    for _ in range(4):
        l,u=sorted(rng.uniform(0,1,2));tt=np.linspace(l,u,11);true=min(p.distance(t) for t in tt)
        for m in methods:
            lb,_=p.lower((l+u)/2,(u-l)/2,m);maxviol=max(maxviol,lb-true);assert lb<=true+1e-10;checks+=len(tt)
summary={m:{'nodes':sum(r[m][1] for r in rows),'safe':sum(r[m][0]=='safe' for r in rows),'collision':sum(r[m][0]=='collision' for r in rows),'unknown':sum(r[m][0]=='unknown' for r in rows),'seconds':times[m]} for m in methods};res={'scenes':len(rows),'checks':checks,'max_positive_bound_violation':maxviol,'summary':summary,'rows':rows};print(json.dumps({k:v for k,v in res.items() if k!='rows'},indent=2));json.dump(res,open('capsule_results.json','w'),indent=2)

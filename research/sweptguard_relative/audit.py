import json,time
import numpy as np
from guard import Pair,certify
from scipy.optimize import minimize_scalar
rng=np.random.default_rng(20261213)
methods=['world','relative','directional','pairwise','lazy']
rows=[];check=0;worst=0.;times={k:0. for k in methods};inv=0
for scene in range(300):
    n=int(rng.integers(4,11));L=rng.uniform(.1,.5,n);i=int(rng.integers(1,n-1));j=int(rng.integers(i+2,n+1));q0=rng.uniform(-2,2,n);dq=rng.uniform(-2,2,n)
    if scene%3==0:dq[:i+1]*=8
    p=Pair(L,q0,dq,i,j);ts=np.linspace(0,1,1001);z=p.a[None,:]+ts[:,None]*p.w[None,:];ds=np.hypot(np.cos(z)@p.L,np.sin(z)@p.L);mins=[ds[0],ds[-1]]
    for k in np.flatnonzero((ds[1:-1]<=ds[:-2])&(ds[1:-1]<=ds[2:]))+1:
        mins.append(minimize_scalar(p.distance,bounds=(ts[k-1],ts[k+1]),method='bounded',options={'xatol':1e-14}).fun)
    ref=min(mins);delta=rng.choice([.001,.01,.05])*rng.choice([-1,1]);radius=max(1e-7,ref+delta)
    expected='collision' if ref<radius else 'safe'
    row={'scene':scene,'expected':expected,'ref':float(ref),'radius':float(radius),'prefix_stress':scene%3==0}
    for method in methods:
        t=time.perf_counter();status,nodes=certify(p,radius,method);times[method]+=time.perf_counter()-t
        assert status==expected or status=='unknown',(scene,method,status,expected)
        row[method]=[status,nodes]
    rows.append(row)
    for _ in range(8):
        x,y=sorted(rng.uniform(0,1,2));m=(x+y)/2;h=(y-x)/2
        tt=np.linspace(x,y,17);qq=q0[None,:]+tt[:,None]*dq;aa=np.cumsum(qq,axis=1);xx=np.cos(aa)*L;yy=np.sin(aa)*L
        direct=np.hypot(xx[:,i:j].sum(1),yy[:,i:j].sum(1))
        for method in methods:
            lb,_=p.lower(m,h,method);worst=max(worst,lb-direct.min());assert lb<=direct.min()+1e-10;check+=len(tt)
    q2=q0.copy();v2=dq.copy();q2[:i+1]+=rng.uniform(-20,20,i+1);v2[:i+1]+=rng.uniform(-20,20,i+1);pp=Pair(L,q2,v2,i,j)
    assert np.array_equal(p.a,pp.a) and np.array_equal(p.w,pp.w)
    inv+=1
summary={m:{'nodes':sum(r[m][1] for r in rows),'safe':sum(r[m][0]=='safe' for r in rows),'collision':sum(r[m][0]=='collision' for r in rows),'unknown':sum(r[m][0]=='unknown' for r in rows),'seconds':times[m],'safe_nodes':sum(r[m][1] for r in rows if r['expected']=='safe')} for m in methods}
result={'scenes':len(rows),'checks':check,'prefix_invariance':inv,'max_positive_bound_violation':worst,'summary':summary,'rows':rows}
print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2));json.dump(result,open('results.json','w'),indent=2)

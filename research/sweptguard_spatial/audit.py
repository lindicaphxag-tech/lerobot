import numpy as np, json,time
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize_scalar
from spatial import Tree,Pair,certify
rng=np.random.default_rng(121326)
methods=['world','relative','directional'];results=[];times=dict.fromkeys(methods,0.);nchecks=0;err=0.;viol=0.;inv=0
for scene in range(180):
    k=int(rng.integers(2,5));na=int(rng.integers(1,4));nb=int(rng.integers(1,4));parents=list(range(-1,k-1))+[k-1]+list(range(k,k+na-1))+[k-1]+list(range(k+na,k+na+nb-1));n=len(parents)
    off=rng.normal(size=(n,3))*.15;axis=rng.normal(size=(n,3));axis/=np.linalg.norm(axis,axis=1,keepdims=True);q=rng.uniform(-2,2,n);dq=rng.uniform(-2,2,n)
    if scene%3==0:dq[:k]*=8
    i=k+na-1 if scene%4 else k-1;j=n-1;p=rng.normal(size=3)*.1;s=rng.normal(size=3)*.1;tree=Tree(parents,off,axis,q,dq);pair=Pair(tree,i,j,p,s)
    def world(t):
        R=[];P=[]
        for h,par in enumerate(parents):
            ro=R[par] if par>=0 else np.eye(3);pos=P[par] if par>=0 else np.zeros(3);P.append(pos+ro@off[h]);R.append(ro@Rotation.from_rotvec(axis[h]*(q[h]+dq[h]*t)).as_matrix())
        return np.linalg.norm(P[j]+R[j]@s-P[i]-R[i]@p)
    tt=np.linspace(0,1,129);ds=np.array([world(t) for t in tt]);mins=[ds[0],ds[-1]]
    for h in np.flatnonzero((ds[1:-1]<=ds[:-2])&(ds[1:-1]<=ds[2:]))+1:mins.append(minimize_scalar(world,bounds=(tt[h-1],tt[h+1]),method='bounded',options={'xatol':1e-13}).fun)
    ref=min(mins);radius=max(1e-6,ref+rng.choice([-.005,-.015,.005,.015]));expected='collision' if radius>ref else 'safe';row={'scene':scene,'expected':expected,'radius':radius,'prefix':k,'stress':scene%3==0}
    for m in methods:
        t=time.perf_counter();status,nodes,leaves=certify(pair,radius,m);times[m]+=time.perf_counter()-t
        assert status==expected or status=='unknown',(scene,m,status,expected);row[m]=[status,nodes]
        if status=='safe':
            leaves.sort();assert leaves[0][0]==0 and leaves[-1][1]==1 and all(x[1]==y[0] for x,y in zip(leaves,leaves[1:]))
    for _ in range(5):
        l,u=sorted(rng.uniform(0,1,2));ts=np.linspace(l,u,9);vals=np.array([world(t) for t in ts]);err=max(err,max(abs(pair.distance(t)-v) for t,v in zip(ts,vals)))
        for m in methods:
            lb,_=pair.lower((l+u)/2,(u-l)/2,m);viol=max(viol,lb-vals.min());assert lb<=vals.min()+1e-10;nchecks+=len(ts)
    q2=q.copy();dq2=dq.copy();q2[:k]+=rng.uniform(-20,20,k);dq2[:k]+=rng.uniform(-20,20,k);p2=Pair(Tree(parents,off,axis,q2,dq2),i,j,p,s)
    assert all(np.array_equal(x,y) for t in [.0,.3,1.] for x,y in zip(pair.state(t),p2.state(t)));inv+=1
    results.append(row)
summary={m:{'nodes':sum(r[m][1] for r in results),'safe':sum(r[m][0]=='safe' for r in results),'collision':sum(r[m][0]=='collision' for r in results),'unknown':sum(r[m][0]=='unknown' for r in results),'seconds':times[m]} for m in methods}
res={'scenes':len(results),'bound_sample_checks':nchecks,'world_relative_max_error':err,'max_positive_bound_violation':viol,'prefix_invariance':inv,'summary':summary,'rows':results};print(json.dumps({k:v for k,v in res.items() if k!='rows'},indent=2));json.dump(res,open('results.json','w'),indent=2)

import json,numpy as np
from fractions import Fraction as F
from tube import robust_certify,robust_replay
from sweep import replay,value
from geometry import exact_segments,dot,sub
rng=np.random.default_rng(612);rows=[]
for i in range(72):
    r=F(1,4);ea=F(1,32);eb=F(1,32);e=ea+eb
    # Parallel segments with a shared cubic translation, and a fixed proxy gap.
    g=[r+2*e,r-2*e,r][i%3]
    trans=[[F(int(v),8) for v in p] for p in rng.integers(-200,201,(4,3))]
    p=[(F(0),F(0),F(0)),(F(1),F(0),F(0)),(F(0),g,F(0)),(F(1),g,F(0))]
    c=[[tuple(v+w for v,w in zip(pj,t)) for t in trans] for pj in p]
    truth=[]
    for j,a in enumerate(c):
        eps=ea if j<2 else eb;d=[]
        for ctrl in a:
            # L1 perturbation bounded by eps; hence Euclidean bound holds.
            q=rng.integers(-4,5,3);delta=[eps*F(int(v),max(1,int(np.abs(q).sum()))) for v in q]
            z=tuple(v+w for v,w in zip(ctrl,delta));assert dot(sub(z,ctrl),sub(z,ctrl))<=eps**2;d.append(z)
        truth.append(d)
    s,n,leaves=robust_certify(c,r,ea,eb,cap=32);expected=['safe','collision','unknown'][i%3];assert s==expected,(i,s,expected)
    if s!='unknown':
        assert robust_replay(c,r,ea,eb,s,leaves)
        # Independently replay the same certificates on perturbed true curves.
        assert replay(truth,r,s,leaves)
    rows.append({'scene':i,'status':s,'nodes':n})
res={'scenes':len(rows),'safe':sum(x['status']=='safe' for x in rows),'collision':sum(x['status']=='collision' for x in rows),'unknown':sum(x['status']=='unknown' for x in rows),'robust_replays':sum(x['status']!='unknown' for x in rows),'rows':rows};print({k:v for k,v in res.items() if k!='rows'});json.dump(res,open('tube_results.json','w'),indent=2)

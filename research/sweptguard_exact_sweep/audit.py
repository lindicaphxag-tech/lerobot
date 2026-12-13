import numpy as np,json,time
from fractions import Fraction as F
from sweep import certify,replay,value
from geometry import exact_segments
rng=np.random.default_rng(512);rows=[];times={'world':0.,'relative':0.};checks=0;inv=0
for i in range(48):
    # Rational cubic trajectories; common translation is deliberately stressed.
    x=rng.integers(-12,13,(4,4,3));x[2:,:,0]+=rng.integers(4,25);scale=F(1,16)
    base=[[[F(int(v))*scale for v in p] for p in a] for a in x]
    trans=rng.integers(-100,101,(4,3))*(1 if i%3==0 else 20)
    c=[[tuple(v+F(int(trans[k,j]))*scale for j,v in enumerate(p)) for k,p in enumerate(a)] for a in base]
    # Fixed threshold for half; near-boundary sampled reference for others.
    sample=[]
    for t in [F(k,16) for k in range(17)]:
        pts=[value(a,t) for a in c];d,_=exact_segments(pts[:2],pts[2:]);sample.append(d)
    rad=F(1,8) if i%2==0 else F(max(1,round(float(min(sample))**.5*1024)+rng.choice([-5,5]).item()),1024)
    row={'i':i,'radius':str(rad)}
    for mode in ['world','relative']:
        t=time.perf_counter();status,n,leaves=certify(c,rad,mode,cap=700);times[mode]+=time.perf_counter()-t
        if status!='unknown':assert replay(c,rad,status,leaves),(i,mode,status);checks+=1
        if status=='safe':assert min(sample)>rad**2
        row[mode]=[status,n]
    assert row['world'][0]==row['relative'][0] or 'unknown' in [row['world'][0],row['relative'][0]]
    s,n,leaves=certify(base,rad,'relative',cap=700);assert [s,n]==row['relative'];inv+=1
    rows.append(row)
    if i%15==0:print(i,flush=True)
res={'scenes':len(rows),'replayed':checks,'translation_invariance':inv,'summary':{m:{'nodes':sum(r[m][1] for r in rows),'seconds':times[m],**{s:sum(r[m][0]==s for r in rows) for s in ['safe','collision','contact','unknown']}} for m in times},'rows':rows};print({k:v for k,v in res.items() if k!='rows'});json.dump(res,open('results.json','w'),indent=2)

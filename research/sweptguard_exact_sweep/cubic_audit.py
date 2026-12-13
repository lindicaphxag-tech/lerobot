import numpy as np,json,time
from scipy.spatial.transform import Rotation
from fractions import Fraction as F
from fk_tube import Model,solve,replay,OFF,RPY,LOW,HIGH,value
from cubic_fk import CubicModel,qstate
from geometry import exact_segments
rng=np.random.default_rng(92126);rows=[];checks=0;inv=0;replays=0;st=time.perf_counter();times={'global':0.,'local':0.}
def fk(q,i,j,B):
    R=np.eye(3);p=np.zeros(3)
    for k in range(i+1,j+1):p+=R@np.array(OFF[k],float);R=R@Rotation.from_euler('x',float(RPY[k])).as_matrix()@Rotation.from_euler('z',q[k]).as_matrix()
    return np.array(B,float)@R.T+p
for k in range(64):
 i=int(rng.integers(0,5));j=int(rng.integers(i+2,8));base=tuple(F(round(float(rng.uniform(float(l),float(u)))*64),64) if l!=u else l for l,u in zip(LOW,HIGH));c=[tuple(max(l,min(u,x+F(int(rng.integers(-96,97)),64))) for x,l,u in zip(base,LOW,HIGH)) for _ in range(4)];A,B=[tuple(tuple(F(int(x),128) for x in p) for p in rng.integers(-9,10,(2,3))) for _ in range(2)]
 sampled=[]
 for t in [F(z,64) for z in range(65)]:
    p=fk(np.array(qstate(c,t)[0],float),i,j,B);ds,_=exact_segments(A,p);sampled.append(float(ds)**.5)
 r=F(1,12) if k%2==0 else max(F(1,1000),F(round(min(sampled)*10000),10000)+F(int(rng.choice([-1,1])),250));row={'scene':k,'pair':[i,j],'radius':str(r)};m=CubicModel(c,i,j,A,B,False)
 for mode in ['global','local']:
    m.local=mode=='local';m.cache={};t0=time.perf_counter();s,n,leaves=solve(m,r,cap=200);times[mode]+=time.perf_counter()-t0
    if s!='unknown':assert replay(m,r,s,leaves);replays+=1
    if s=='safe':assert min(sampled)>float(r)-1e-12
    row[mode]=[s,n]
 assert row['global'][0]==row['local'][0] or 'unknown' in [row['global'][0],row['local'][0]]
 for l,u in [(F(0),F(1)),(F(1,4),F(1,2)),(F(3,4),F(1))]:
    ctrl,e=m.tube(l,u);assert all(x<=y for x,y in zip(m.bound(l,u),m.global_M))
    for x in [F(z,8) for z in range(9)]:
       t=l+(u-l)*x;p=fk(np.array(qstate(c,t)[0],float),i,j,B);proxy=np.array([value(a,x) for a in ctrl[2:]],float);assert float(np.max(np.linalg.norm(p-proxy,axis=1)))<=float(e)+1e-12;checks+=2
 # exact agreement with original affine FK for degree-elevated linear curves
 q=c[0];d=[y-x for x,y in zip(q,c[-1])];cc=[tuple(x+F(z,3)*dx for x,dx in zip(q,d)) for z in range(4)];cm=CubicModel(cc,i,j,A,B);am=Model(q,d,i,j,A,B)
 for t in [F(0),F(1,3),F(1)]:assert cm.state(t)==am.state(t)
 assert cm.global_M==am.M;inv+=1
 rows.append(row)
 if k%8==0:print(row,flush=True)
res={'scenes':len(rows),'sample_endpoint_checks':checks,'affine_reduction':inv,'replays':replays,'summary':{m:{'nodes':sum(r[m][1] for r in rows),'seconds':times[m],**{s:sum(r[m][0]==s for r in rows) for s in ['safe','collision','unknown']}} for m in times},'seconds':time.perf_counter()-st,'rows':rows};print({k:v for k,v in res.items() if k!='rows'});json.dump(res,open('results.json','w'),indent=2)

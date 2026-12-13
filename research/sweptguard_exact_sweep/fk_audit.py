import numpy as np,json,time
from scipy.spatial.transform import Rotation
from fractions import Fraction as F
from fk_tube import Model,solve,replay,OFF,RPY,LOW,HIGH,centers,value,mid,rad
from geometry import exact_segments
rng=np.random.default_rng(2126);rows=[];checks=0;maxex=0.;miderr=0.;st=time.perf_counter()
def fk(q,i,j,B):
    R=np.eye(3);p=np.zeros(3)
    for k in range(i+1,j+1):
        p+=R@np.array(OFF[k],float);R=R@Rotation.from_euler('x',float(RPY[k])).as_matrix()@Rotation.from_euler('z',q[k]).as_matrix()
    return np.array(B,float)@R.T+p
for k in range(96):
 i=int(rng.integers(0,5));j=int(rng.integers(i+2,8));q=tuple(F(round(float(rng.uniform(float(l),float(u)))*64),64) if l!=u else l for l,u in zip(LOW,HIGH));q=tuple(max(l,min(u,x)) for x,l,u in zip(q,LOW,HIGH));b=tuple(max(l,min(u,x+F(int(rng.integers(-64,65)),64))) for x,l,u in zip(q,LOW,HIGH));d=tuple(y-x for x,y in zip(q,b));A,B=[tuple(tuple(F(int(x),128) for x in p) for p in rng.integers(-9,10,(2,3))) for _ in range(2)];m=Model(q,d,i,j,A,B)
 # Independent numerical FK and sampled gap to set half the thresholds.
 sampled=[]
 for t in np.linspace(0,1,65):
    p=fk(np.array(q,float)+t*np.array(d,float),i,j,B);ds,_=exact_segments(A,p);sampled.append(float(ds)**.5)
 r=F(1,12) if k%2==0 else max(F(1,1000),F(round(min(sampled)*10000),10000)+F(int(rng.choice([-1,1])),250));s,n,leaves=solve(m,r,cap=200);ok=replay(m,r,s,leaves) if s!='unknown' else False
 assert s=='unknown' or ok
 if s=='safe':assert min(sampled)>float(r)-1e-12
 # Check the rational tube against independently evaluated floating FK.
 for l,u in [(F(0),F(1)),(F(1,4),F(1,2)),(F(3,4),F(1))]:
  c,e=m.tube(l,u)
  for x in [F(z,8) for z in range(9)]:
   t=l+(u-l)*x;p=fk(np.array(q,float)+float(t)*np.array(d,float),i,j,B);proxy=np.array([value(a,x) for a in c[2:]],float);ex=float(np.max(np.linalg.norm(p-proxy,axis=1)))-float(e);maxex=max(maxex,ex);assert ex<=1e-12;checks+=2
 rows.append({'scene':k,'pair':[i,j],'radius':str(r),'status':s,'nodes':n,'replay':ok});print(rows[-1],flush=True)
res={'scenes':len(rows),'summary':{s:sum(r['status']==s for r in rows) for s in ['safe','collision','unknown']},'nodes':sum(r['nodes'] for r in rows),'replays':sum(r['replay'] for r in rows),'sample_endpoint_checks':checks,'max_positive_sample_tube_violation':maxex,'seconds':time.perf_counter()-st,'rows':rows};print(res);json.dump(res,open('fk_results.json','w'),indent=2)

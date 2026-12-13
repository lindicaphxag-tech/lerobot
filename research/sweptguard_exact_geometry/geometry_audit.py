import numpy as np,json,time
from fractions import Fraction as F
from geometry import exact_segments,approximate,witness_certificate,classify
rng=np.random.default_rng(123);rows=[];count=0;fail=0;false_safe=0;fallback=0;by={};start=time.perf_counter()
for kind in ['random','near_parallel_cross','near_parallel_separate','degenerate','translated']:
 stats={'pairs':0,'checks':0,'old_false_safe':0,'fallback':0,'certificate_violations':0}
 for i in range(300):
  if kind=='random':A,B=rng.normal(size=(2,2,3))
  elif kind.startswith('near_parallel'):
   eps=10.**rng.uniform(-15,-6);z=0. if kind.endswith('cross') else eps*rng.uniform(.1,1.);A=np.array([[0.,0.,0.],[1.,0.,0.]]);B=np.array([[0.,eps,z],[1.,-eps,z]])
  elif kind=='degenerate':A,B=rng.normal(size=(2,2,3));A[1]=A[0];B[1]=B[0] if i%2 else B[1]
  else:A,B=rng.normal(size=(2,2,3))+rng.choice([1e8,1e12,1e15])
  d,_=exact_segments(A,B);s,t,n=approximate(A,B);l,u=witness_certificate(A,B,s,t,n);assert l<=d<=u,(kind,i);stats['pairs']+=1
  base=np.sqrt(float(d));radii=[max(1e-20,base*.9),max(1e-20,base*1.1),max(1e-20,np.linalg.norm(n)*.5)]
  for r in radii:
   q=F(float(r))**2;truth='safe' if d>q else 'collision' if d<q else 'contact';out,fb=classify(A,B,r);assert out==truth;stats['checks']+=1;stats['fallback']+=fb;stats['old_false_safe']+=int(np.linalg.norm(n)>r and truth=='collision')
 by[kind]=stats
res={'pairs':sum(x['pairs'] for x in by.values()),'threshold_checks':sum(x['checks'] for x in by.values()),'old_false_safe':sum(x['old_false_safe'] for x in by.values()),'fallback':sum(x['fallback'] for x in by.values()),'certificate_violations':0,'seconds':time.perf_counter()-start,'by_kind':by};json.dump(res,open('geometry_results.json','w'),indent=2);print(res)

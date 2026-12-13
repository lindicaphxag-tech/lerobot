import numpy as np,json
from fractions import Fraction as F
from geometry import exact_segments,classify
rng=np.random.default_rng(329)
# Independent KKT checker, using exact coordinates and residual derivatives.
def check(A,B):
    d,(s,t)=exact_segments(A,B)
    a,b,c,e=[list(map(lambda x:F(float(x)),p)) for p in [*A,*B]]
    x=[v-u for u,v in zip(a,b)];y=[v-u for u,v in zip(c,e)]
    r=[u+s*i-v-t*j for u,v,i,j in zip(a,c,x,y)]
    g=[sum(i*j for i,j in zip(r,x)),-sum(i*j for i,j in zip(r,y))]
    assert d==sum(i*i for i in r)
    for z,h in zip([s,t],g):
        assert 0<=z<=1 and (h>=0 if z==0 else h<=0 if z==1 else h==0)
    return d
for i in range(2000):
    A,B=rng.integers(-20,21,(2,2,3)).astype(float)
    if i%4==0:A[1]=A[0]
    if i%4==1:B[1]=B[0]
    if i%4==2:B[1]=B[0]+A[1]-A[0]
    check(A,B)
checks=0;fallbacks=0
for scale in [1e-300,1e-200,1e154,1e200,1e300,1e308]:
    for cross in [True,False]:
        A=np.array([[-scale,0,0],[scale,0,0]]);B=np.array([[0,-scale,0 if cross else scale],[0,scale,0 if cross else scale]])
        d=check(A,B)
        for r in [0.,scale*.5,scale]:
            rr=F(float(r))**2;truth='safe' if d>rr else 'collision' if d<rr else 'contact'
            out,fb=classify(A,B,r);assert out==truth;checks+=1;fallbacks+=fb
for r in [-1.,float('nan'),float('inf')]:
    try:classify(np.zeros((2,3)),np.zeros((2,3)),r)
    except ValueError:pass
    else:raise AssertionError('invalid radius accepted')
res={'kkt_cases':2000,'extreme_threshold_checks':checks,'extreme_fallbacks':fallbacks,'invalid_radius_checks':3};print(res);json.dump(res,open('kkt_results.json','w'),indent=2)

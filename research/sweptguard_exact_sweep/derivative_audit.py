"""Independent high-precision fourth derivatives, numerical sanity check only."""
import numpy as np,mpmath as mp,json,time
from fractions import Fraction as F
from fk_tube import OFF,RPY,LOW,HIGH,S
from cubic_fk import CubicModel
mp.mp.dps=70
rng=np.random.default_rng(612);checks=0;ratio=0.;start=time.perf_counter()
M=lambda x:mp.mpf(x.numerator)/x.denominator
for k in range(16):
    c=[tuple(max(l,min(u,F(int(rng.integers(-128,129)),64))) for l,u in zip(LOW,HIGH)) for _ in range(4)]
    i=int(rng.integers(0,5));j=int(rng.integers(i+2,8));B=[(F(1,32),F(1,16),F(0)),(F(-1,32),F(0),F(1,16))];mod=CubicModel(c,i,j,B,B)
    def fk(t,p):
        v=mp.matrix(list(map(M,p)));s=1-t
        for h in range(j,i,-1):
            a,b,d,e=[M(x[h]) for x in c];theta=s**3*a+3*s*s*t*b+3*s*t*t*d+t**3*e
            cs,sn=mp.cos(theta),mp.sin(theta);co,si=mp.cos(M(RPY[h])),mp.sin(M(RPY[h]));v=mp.matrix(list(map(M,OFF[h])))+mp.matrix([[1,0,0],[0,co,-si],[0,si,co]])*mp.matrix([[cs,-sn,0],[sn,cs,0],[0,0,1]])*v
        return v
    for l,u in [(F(0),F(1,4)),(F(1,2),F(3,4)),(F(3,4),F(1))]:
        t=(l+u)/2;bounds=mod.bound(l,u)
        for p,b in zip(B,bounds):
            d4=[mp.diff(lambda x:fk(x,p)[h],M(t),4) for h in range(3)];norm=mp.sqrt(sum(x*x for x in d4));assert norm<=M(b)+mp.mpf('1e-50');ratio=max(ratio,float(norm/M(b)) if b else 0.);checks+=1
print(res:={'cases':16,'fourth_derivative_norm_checks':checks,'precision_digits':mp.mp.dps,'max_observed_bound_ratio':ratio,'seconds':time.perf_counter()-start});json.dump(res,open('derivative_results.json','w'),indent=2)

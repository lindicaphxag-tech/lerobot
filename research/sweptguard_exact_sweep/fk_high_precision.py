"""Independent reverse-order FK and derivative, high precision diagnostic."""
import numpy as np,mpmath as mp,json
from fractions import Fraction as F
from fk_tube import Model,OFF,RPY,LOW,HIGH,S,trig
mp.mp.dps=90
rng=np.random.default_rng(932);n=0;tc=0;minslack=mp.inf
M=lambda x:mp.mpf(x.numerator)/x.denominator
for k in range(256):
 x=F(int(rng.integers(-4096,4097)),1024);c,s=trig(x)
 for val,b in [(mp.cos(M(x)),c),(mp.sin(M(x)),s)]:
  assert mp.mpf(b[0])/S<=val<=mp.mpf(b[1])/S;tc+=1
for i in range(30):
 q=tuple(max(l,min(u,F(int(rng.integers(-128,129)),64))) for l,u in zip(LOW,HIGH));end=tuple(max(l,min(u,x+F(int(rng.integers(-64,65)),64))) for x,l,u in zip(q,LOW,HIGH));d=tuple(y-x for x,y in zip(q,end));a=int(rng.integers(0,5));b=int(rng.integers(a+2,8));A=B=[(F(1,32),F(1,16),F(0)),(F(-1,32),F(0),F(1,16))];mod=Model(q,d,a,b,A,B)
 def fk(t,p):
  v=mp.matrix(list(map(M,p)))
  for j in range(b,a,-1):
   x=M(q[j])+M(d[j])*t;cs,sn=mp.cos(x),mp.sin(x);c,s=mp.cos(M(RPY[j])),mp.sin(M(RPY[j]));v=mp.matrix(list(map(M,OFF[j])))+mp.matrix([[1,0,0],[0,c,-s],[0,s,c]])*mp.matrix([[cs,-sn,0],[sn,cs,0],[0,0,1]])*v
  return v
 for t in [F(0),F(1,7),F(1,2),F(1)]:
  for p,(pos,vel) in zip(B,mod.state(t)):
   v=fk(M(t),p);der=[mp.diff(lambda x:fk(x,p)[j],M(t)) for j in range(3)]
   for x,interval in zip(list(v)+der,pos+vel):
    l,u=[mp.mpf(z)/S for z in interval];slack=min(x-l,u-x);minslack=min(minslack,slack);assert slack>=0,(i,t,x,l,u);n+=1
res={'trig_enclosure_checks':tc,'fk_position_velocity_checks':n,'min_interval_slack':str(minslack),'precision_digits':mp.mp.dps};print(res);json.dump(res,open('fk_high_precision_results.json','w'),indent=2)

import json,time
from scipy.optimize import minimize_scalar
from panda_guard import *
def world(c,i,j,A,B,t):
 q,_=evalq(c,t);T=np.eye(4);Ts=[]
 for k in range(8):
  M=np.eye(4);M[:3,3]=OFFSET[k];M[:3,:3]=Rotation.from_euler('xyz',[RPY[k],0,0]).as_matrix()@Rotation.from_rotvec([0,0,q[k]]).as_matrix();T=T@M;Ts.append(T.copy())
 a=A@Ts[i][:3,:3].T+Ts[i][:3,3];b=B@Ts[j][:3,:3].T+Ts[j][:3,3];x,y=segment_witness(*a,*b);return np.linalg.norm(x-y)
def main():
 rng=np.random.default_rng(20261213);modes=['world','relative','directional','local'];rows=[];times=dict.fromkeys(modes,0.);checks=0;err=0.;viol=0.
 for s in range(120):
  i=int(rng.integers(0,5));j=int(rng.integers(i+2,8));c=rng.uniform(LOW,HIGH,(4,8));duration=max(1.,np.max(np.abs(3*np.diff(c[:,:7],axis=0))/VMAX[:7]));A=rng.uniform(-.07,.07,(2,3));B=rng.uniform(-.07,.07,(2,3));p=Pair(c,i,j,A,B)
  ts=np.linspace(0,1,65);ds=np.array([world(c,i,j,A,B,t) for t in ts]);mins=[ds[0],ds[-1]]
  for k in np.flatnonzero((ds[1:-1]<=ds[:-2])&(ds[1:-1]<=ds[2:]))+1:mins.append(minimize_scalar(lambda t:world(c,i,j,A,B,t),bounds=(ts[k-1],ts[k+1]),method='bounded',options={'xatol':1e-13}).fun)
  ref=min(mins);radius=.08 if s%2 else max(1e-6,ref+rng.choice([-.003,-.01,.003,.01]));expected='safe' if radius<ref else 'collision';row={'scene':s,'expected':expected,'duration_s':duration,'radius':radius,'pair':[i,j]}
  for mode in modes:
   t0=time.perf_counter();st,n,leaves=certify(p,radius,mode);times[mode]+=time.perf_counter()-t0;assert st==expected or st=='unknown',(s,mode,st,expected);row[mode]=[st,n]
   if st=='safe':
    z=sorted(leaves);assert z[0][0]==0 and z[-1][1]==1 and all(a[1]==b[0] for a,b in zip(z,z[1:]))
  for _ in range(2):
   l,u=sorted(rng.uniform(0,1,2));tt=np.linspace(l,u,9);d=np.array([world(c,i,j,A,B,t) for t in tt]);err=max(err,max(abs(p.distance(t)-v) for t,v in zip(tt,d)))
   for m in modes:
    lb,_=p.lower(l,u,m);viol=max(viol,lb-d.min());assert lb<=d.min()+1e-9;checks+=len(tt)
  rows.append(row)
 res={'scenes':len(rows),'bound_samples':checks,'fk_max_distance_error':err,'max_positive_sample_violation':viol,'summary':{m:{'nodes':sum(r[m][1] for r in rows),'safe':sum(r[m][0]=='safe' for r in rows),'collision':sum(r[m][0]=='collision' for r in rows),'unknown':sum(r[m][0]=='unknown' for r in rows),'seconds':times[m]} for m in modes},'rows':rows};json.dump(res,open('results.json','w'),indent=2);print({k:v for k,v in res.items() if k!='rows'})
if __name__=='__main__':main()

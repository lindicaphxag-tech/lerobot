"""Independent interval replay, normalized axes, direct inverse-order FK.
Uses mpmath interval arithmetic, not a formally verified arithmetic stack.
"""
import json,time
import numpy as np
from mpmath import iv
from spatial import Tree,Pair,certify
iv.dps=40

def I(x):return iv.mpf(float(x))
def cross(a,b):return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def dot(a,b):return sum(x*y for x,y in zip(a,b))
class Replay:
    def __init__(self,pair):
        t=pair.tree;self.paths=pair.paths;self.points=[[I(x) for x in p] for p in (pair.p,pair.q)]
        self.off=[[I(x) for x in v] for v in t.offset];self.axes=[]
        for a in t.axis:
            a=[I(x) for x in a];n=iv.sqrt(dot(a,a));self.axes.append([x/n for x in a])
        self.q=list(map(I,t.q));self.dq=list(map(I,t.dq))
    def point(self,path,p,t):
        for j in path[::-1]:
            a=self.axes[j];theta=self.q[j]+self.dq[j]*t;c=iv.cos(theta);s=iv.sin(theta);w=cross(a,p);z=dot(a,p)
            p=[self.off[j][i]+c*p[i]+s*w[i]+(1-c)*z*a[i] for i in range(3)]
        return p
    def dist2(self,l,u):
        t=iv.mpf([float(l),float(u)]);a,b=[self.point(path,p,t) for path,p in zip(self.paths,self.points)];return sum((x-y)**2 for x,y in zip(a,b))
    def verify(self,rad,leaves,maxnodes=20000):
        rsq=I(rad)**2;stack=sorted(leaves);n=0
        if not stack or stack[0][0]!=0 or stack[-1][1]!=1 or any(a[1]!=b[0] or a[0]>=a[1] for a,b in zip(stack,stack[1:])) or stack[-1][0]>=stack[-1][1]:return False,0
        while stack:
            if n>=maxnodes:return False,n
            l,u=stack.pop();n+=1
            if self.dist2(l,u)>rsq:continue
            if u-l<2**-25:return False,n
            m=(l+u)/2;stack.extend([(l,m),(m,u)])
        return True,n

def main():
    rng=np.random.default_rng(777);rows=[];start=time.perf_counter()
    for scene in range(30):
        parents=[-1,0,1,2,1,4];off=rng.normal(0,.15,(6,3));axis=rng.normal(size=(6,3));axis/=np.linalg.norm(axis,axis=1,keepdims=True);q=rng.uniform(-2,2,6);dq=rng.uniform(-2,2,6);dq[:2]*=8
        p=Pair(Tree(parents,off,axis,q,dq),3,5,rng.normal(0,.1,3),rng.normal(0,.1,3));sample=min(p.distance(t) for t in np.linspace(0,1,257));rad=max(1e-6,sample+(.01 if scene%2 else -.01));s,n,leaves=certify(p,rad,'directional');r=Replay(p)
        if s=='safe':ok,m=r.verify(rad,leaves)
        elif s=='collision':ok=bool(r.dist2(*leaves[0])<I(rad)**2);m=1
        else:ok=False;m=0
        rows.append({'scene':scene,'status':s,'verified':ok,'direction_nodes':n,'interval_nodes':m});print(scene,s,ok,m,flush=True)
    res={'rows':rows,'passed':sum(r['verified'] for r in rows),'safe':sum(r['status']=='safe' for r in rows),'collision':sum(r['status']=='collision' for r in rows),'interval_nodes':sum(r['interval_nodes'] for r in rows),'seconds':time.perf_counter()-start};json.dump(res,open('interval_results.json','w'),indent=2);print({k:v for k,v in res.items() if k!='rows'})
if __name__=='__main__':main()

"""Relative kinematic tree sphere distance bounds. Float64, not safety rated."""
import numpy as np

class Tree:
    def __init__(self,parent,offset,axis,q,dq):
        self.parent=np.asarray(parent); self.offset=np.asarray(offset);self.axis=np.asarray(axis);self.q=np.asarray(q);self.dq=np.asarray(dq)
        self.K=np.array([[[0,-z,y],[z,0,-x],[-y,x,0]] for x,y,z in self.axis]);self.K2=self.K@self.K
        self.paths=[]
        for i,p in enumerate(parent): self.paths.append((self.paths[p] if p>=0 else [])+[i])
    def path_state(self,path,point,t):
        R=np.eye(3);D=np.zeros((3,3));p=np.zeros(3);v=p.copy()
        for i in path:
            p+=R@self.offset[i];v+=D@self.offset[i]
            a=self.q[i]+self.dq[i]*t;K=self.K[i];M=np.eye(3)+np.sin(a)*K+(1-np.cos(a))*self.K2[i]
            D=D@M+R@(M@K)*self.dq[i];R=R@M
        return p+R@point,v+D@point
    def bounds(self,path,point):
        w=0.;s=0.;a=0.
        for i in path:
            r=np.linalg.norm(self.offset[i]);s+=r*w;a+=r*w*w;w+=abs(self.dq[i])
        r=np.linalg.norm(point);return s+r*w,a+r*w*w

class Pair:
    def __init__(self,tree,i,j,p,q):
        self.tree=tree;self.p=np.asarray(p);self.q=np.asarray(q);self.world_paths=(tree.paths[i],tree.paths[j]);a,b=self.world_paths;k=0
        while k<min(len(a),len(b)) and a[k]==b[k]:k+=1
        self.paths=(a[k:],b[k:]);self.prefix=k
        self.world_speed=sum(tree.bounds(x,y)[0] for x,y in zip(self.world_paths,(self.p,self.q)))
        self.speed,self.acc=np.sum([tree.bounds(x,y) for x,y in zip(self.paths,(self.p,self.q))],axis=0)
    def state(self,t):
        a,da=self.tree.path_state(self.paths[0],self.p,t);b,db=self.tree.path_state(self.paths[1],self.q,t);return b-a,db-da
    def distance(self,t):return np.linalg.norm(self.state(t)[0])
    def lower(self,m,h,method):
        r,v=self.state(m);d=np.linalg.norm(r)
        if method=='world':return d-h*self.world_speed,d
        b=d-h*self.speed
        if method=='directional' and d>0:b=max(b,d-h*abs(r@v/d)-.5*h*h*self.acc)
        return b,d

def certify(pair,radius,method,max_nodes=5000,tol=2**-14):
    todo=[(0.,1.)];n=0;unknown=False;leaves=[];eps=1e-11
    while todo:
        if n>=max_nodes:return 'unknown',n,[]
        l,u=todo.pop();m=(l+u)/2;lb,d=pair.lower(m,(u-l)/2,method);n+=1
        if d<radius-eps:return 'collision',n,[(m,m)]
        if lb>radius+eps:leaves.append((l,u));continue
        if u-l<=tol:unknown=True;continue
        todo.extend([(m,u),(l,m)])
    return ('unknown' if unknown else 'safe'),n,leaves

"""Planar serial-chain endpoint sphere separation, affine joint trajectories.
Real-arithmetic bounds evaluated in float64; not directed-rounded certificates.
"""
import numpy as np

class Pair:
    def __init__(self,L,q0,dq,i,j):
        self.L=np.asarray(L)[i:j]; self.i=i;self.j=j
        w=np.cumsum(dq)
        self.a=np.r_[0.,np.cumsum(q0[i+1:j])]; self.w=np.r_[0.,np.cumsum(dq[i+1:j])]
        self.world_speed=np.dot(L[:i],abs(w[:i]))+np.dot(L[:j],abs(w[:j]))
        self.relative_speed=np.dot(self.L,abs(self.w))
        self.acc=np.dot(self.L,self.w**2)
        u,v=np.triu_indices(j-i,1)
        self.amp=2*self.L[u]*self.L[v];self.pa=self.a[v]-self.a[u];self.pw=self.w[v]-self.w[u]
        self.const=np.dot(self.L,self.L);self.sqacc=np.dot(self.amp,self.pw**2)
    def distance(self,t):
        x=self.a+self.w*t
        return np.hypot(np.dot(self.L,np.cos(x)),np.dot(self.L,np.sin(x)))
    def lower(self,m,h,method,radius=None):
        x=self.a+self.w*m;c=np.cos(x);s=np.sin(x)
        r=np.array([self.L@c,self.L@s]);d=np.linalg.norm(r)
        if method=='world': return d-h*self.world_speed,d
        lb=d-h*self.relative_speed
        if method=='relative': return lb,d
        if d>0:
            dr=np.array([-(self.L*self.w)@s,(self.L*self.w)@c]);lb=max(lb,d-abs(r@dr/d)*h-.5*self.acc*h*h)
        if method=='directional' or (method=='lazy' and radius is not None and (lb>radius+1e-12*(1+sum(self.L)) or d<radius-1e-12*(1+sum(self.L)))): return lb,d
        z=self.pa+self.pw*m; dz=-np.dot(self.amp*self.pw,np.sin(z));sq=d*d-abs(dz)*h-.5*self.sqacc*h*h
        half=abs(self.pw)*h; l=z-half;u=z+half
        mn=np.minimum(np.cos(l),np.cos(u));contains=(np.ceil((l-np.pi)/(2*np.pi))<=np.floor((u-np.pi)/(2*np.pi)))
        mn=np.where(contains,-1.,mn)
        sq=max(sq,self.const+self.amp@mn)
        return max(lb,np.sqrt(max(0.,sq))),d

def certify(pair,radius,method,tol=2**-13,max_nodes=20000):
    stack=[(0.,1.)];n=0;unknown=False
    while stack:
        if n>=max_nodes:return 'unknown',n
        l,u=stack.pop();m=(l+u)/2;h=(u-l)/2;n+=1
        lb,d=pair.lower(m,h,method,radius)
        eps=1e-12*(1+sum(pair.L))
        if d<radius-eps:return 'collision',n
        if lb>radius+eps:continue
        if u-l<=tol:unknown=True;continue
        stack.extend([(m,u),(l,m)])
    return ('unknown' if unknown else 'safe'),n

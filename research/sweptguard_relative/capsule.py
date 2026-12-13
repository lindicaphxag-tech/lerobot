"""Planar serial-chain capsule self-collision bounds, affine joint trajectories."""
import numpy as np

def nearest(p,a,b):
    v=b-a
    return a+np.clip(np.dot(p-a,v)/np.dot(v,v),0,1)*v

def witnesses(a,b,c,d):
    u=b-a;v=d-c;w=c-a
    cross=lambda x,y:x[0]*y[1]-x[1]*y[0]
    det=cross(u,v)
    if det!=0:
        s=cross(w,v)/det;t=cross(w,u)/det
        if 0<=s<=1 and 0<=t<=1:
            z=a+s*u;return z,z
    cand=[(a,nearest(a,c,d)),(b,nearest(b,c,d)),(nearest(c,a,b),c),(nearest(d,a,b),d)]
    return min(cand,key=lambda p:np.dot(p[1]-p[0],p[1]-p[0]))

class CapsulePair:
    def __init__(self,L,q0,dq,i,j):
        self.L=L[i:j+1];self.fixed=np.array([L[i],0.]);self.zero=np.zeros(2)
        w=np.cumsum(dq);speeds=np.cumsum(L*abs(w));self.world_speed=speeds[i]+speeds[j]
        self.a=np.r_[0.,np.cumsum(q0[i+1:j+1])];self.w=np.r_[0.,np.cumsum(dq[i+1:j+1])]
        self.rel_speed=self.L@abs(self.w);self.acc=np.cumsum(self.L*self.w**2)[-2:]
    def geom(self,t):
        z=self.a+self.w*t;p=np.cumsum(self.L[:,None]*np.stack([np.cos(z),np.sin(z)],axis=1),axis=0)
        return z,p[-2:]
    def distance(self,t):
        _,p=self.geom(t);a,b=witnesses(self.zero,self.fixed,*p);return np.linalg.norm(b-a)
    def lower(self,m,h,method,radius=None):
        z,p=self.geom(m);a,b=witnesses(self.zero,self.fixed,*p);d=np.linalg.norm(b-a)
        if method=='world':return d-h*self.world_speed,d
        lb=d-h*self.rel_speed
        if method=='relative' or d==0:return lb,d
        n=(b-a)/d
        vel=np.cumsum((self.L*self.w)[:,None]*np.stack([-np.sin(z),np.cos(z)],axis=1),axis=0)[-2:]
        projection=np.min(p@n-h*abs(vel@n)-.5*h*h*self.acc)-max(0.,self.fixed@n)
        return max(lb,projection),d

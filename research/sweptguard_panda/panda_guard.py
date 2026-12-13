"""Panda kinematics from MoveIt URDF; synthetic capsule proxies."""
import numpy as np
from scipy.spatial.transform import Rotation
OFFSET=np.array([[0,0,.333],[0,0,0],[0,-.316,0],[.0825,0,0],[-.0825,.384,0],[0,0,0],[.088,0,0],[0,0,.107]])
RPY=np.array([0,-1.57079632679,1.57079632679,1.57079632679,-1.57079632679,1.57079632679,1.57079632679,0])
FIX=Rotation.from_euler('x',RPY[:,None]).as_matrix();LOW=np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-.0175,-2.8973,0]);HIGH=np.array([2.8973,1.7628,2.8973,.0175,2.8973,3.7525,2.8973,0]);VMAX=np.array([2.3925]*4+[2.871]*3+[0.]);LENGTH=np.linalg.norm(OFFSET,axis=1);K=np.array([[0,-1,0],[1,0,0],[0,0,0.]])
def split(c,t):
 p=[np.asarray(c)]
 for _ in range(len(c)-1):p.append((1-t)*p[-1][:-1]+t*p[-1][1:])
 return np.array([x[0] for x in p]),np.array([x[-1] for x in p[::-1]])
def subcurve(c,l,u):return split(split(c,u)[0],l/u)[1]
def evalq(c,t):
 s=1-t;return s**3*c[0]+3*s*s*t*c[1]+3*s*t*t*c[2]+t**3*c[3],3*(s*s*(c[1]-c[0])+2*s*t*(c[2]-c[1])+t*t*(c[3]-c[2]))
def fk(q,d,first,last,pts):
 R=np.eye(3);D=np.zeros((3,3));p=np.zeros(3);v=p.copy()
 for i in range(first,last+1):
  p+=R@OFFSET[i];v+=D@OFFSET[i];co,si=np.cos(q[i]),np.sin(q[i]);z=np.array([[co,-si,0],[si,co,0],[0,0,1.]]);M=FIX[i]@z;D=D@M+(R@M@K)*d[i];R=R@M
 return pts@R.T+p,pts@D.T+v
def segment_witness(a,b,c,d):
 x=b-a;y=d-c;w=a-c;xx=x@x;yy=y@y;xy=x@y;det=xx*yy-xy*xy
 def project(p,u,v):
  z=v-u;return u+np.clip((p-u)@z/(z@z),0,1)*z if z@z>0 else u
 pairs=[(a,project(a,c,d)),(b,project(b,c,d)),(project(c,a,b),c),(project(d,a,b),d)]
 if det>1e-28:
  s=(xy*(y@w)-yy*(x@w))/det;t=(xx*(y@w)-xy*(x@w))/det
  if 0<=s<=1 and 0<=t<=1:pairs.append((a+s*x,c+t*y))
 return min(pairs,key=lambda p:np.sum((p[0]-p[1])**2))
def speed_acc(first,last,pts,W,A):
 w=a=s=b=0.
 for i in range(first,last+1):s+=LENGTH[i]*w;b+=LENGTH[i]*(w*w+a);w+=W[i];a+=A[i]
 r=np.linalg.norm(pts,axis=1);return s+r*w,b+r*(w*w+a)
class Pair:
 def __init__(self,c,i,j,ptsA,ptsB):
  self.c=np.asarray(c);self.i=i;self.j=j;self.A=np.asarray(ptsA);self.B=np.asarray(ptsB);self.W=np.max(abs(3*np.diff(c,axis=0)),axis=0);self.Acc=np.max(abs(6*np.diff(c,n=2,axis=0)),axis=0)
  self.global_speed=sum(max(speed_acc(0,k,p,self.W,self.Acc)[0]) for k,p in [(i,self.A),(j,self.B)]);self.rel_speed=max(speed_acc(i+1,j,self.B,self.W,self.Acc)[0])
 def geom(self,t):
  q,d=evalq(self.c,t);return fk(q,d,self.i+1,self.j,self.B)
 def distance(self,t):
  b,_=self.geom(t);x,y=segment_witness(*self.A,*b);return np.linalg.norm(y-x)
 def lower(self,l,u,mode):
  m=(l+u)/2;h=(u-l)/2;b,d=self.geom(m);x,y=segment_witness(*self.A,*b);r=y-x;dist=np.linalg.norm(r)
  # Witness distance is an upper bound, not a safe lower bound in
  # near-parallel cases. A separating projection is always a lower bound.
  n=r/dist if dist>0 else np.zeros(3)
  mid_lower=max(0.,np.min(b@n)-np.max(self.A@n))
  if mode=='world':return mid_lower-h*self.global_speed,dist
  if mode=='relative':return mid_lower-h*self.rel_speed,dist
  if mode=='directional':W,A=self.W,self.Acc
  else:
   c=subcurve(self.c,l,u);W=np.max(abs(3*np.diff(c,axis=0)),axis=0)/(u-l);A=np.max(abs(6*np.diff(c,n=2,axis=0)),axis=0)/(u-l)**2
  v,acc=speed_acc(self.i+1,self.j,self.B,W,A);lb=mid_lower-h*max(v)
  if dist>0:
   lb=max(lb,np.min(b@n-h*abs(d@n)-.5*h*h*acc)-np.max(self.A@n))
  return lb,dist
def certify(p,radius,mode,maxnodes=600):
 todo=[(0.,1.)];n=0;unknown=False;leaves=[]
 while todo:
  if n>=maxnodes:return 'unknown',n,[]
  l,u=todo.pop();n+=1;lb,d=p.lower(l,u,mode)
  if d<radius-1e-10:return 'collision',n,[((l+u)/2,)*2]
  if lb>radius+1e-10:leaves.append((l,u));continue
  if u-l<2**-16:unknown=True;continue
  m=(l+u)/2;todo.extend([(m,u),(l,m)])
 return ('unknown' if unknown else 'safe'),n,leaves

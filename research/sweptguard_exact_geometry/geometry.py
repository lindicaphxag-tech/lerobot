"""Exact binary-input segment distance squared and primal/dual witness verifier.
Fractions certify the supplied endpoints, not uncertainty in kinematics.
"""
from fractions import Fraction as F
import math
import numpy as np

def vec(x):
    return tuple(F(t) if isinstance(t,F) else F(float(t)) for t in x)
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def mul(a,s):return tuple(x*s for x in a)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def clamp(x):return max(F(0),min(F(1),x))

def exact_segments(A,B):
    a,b=map(vec,A);c,d=map(vec,B);x=sub(b,a);y=sub(d,c);w=sub(a,c)
    xx=dot(x,x);yy=dot(y,y);xy=dot(x,y);xw=dot(x,w);yw=dot(y,w)
    pairs=[(F(0),clamp(yw/yy) if yy else F(0)),(F(1),clamp((yw+xy)/yy) if yy else F(0)),(clamp(-xw/xx) if xx else F(0),F(0)),(clamp((xy-xw)/xx) if xx else F(0),F(1))]
    det=xx*yy-xy*xy
    if det>0:
        s=(xy*yw-yy*xw)/det;t=(xx*yw-xy*xw)/det
        if 0<=s<=1 and 0<=t<=1:pairs.append((s,t))
    def ds(st):
        s,t=st;r=sub(add(w,mul(x,s)),mul(y,t));return dot(r,r)
    st=min(pairs,key=ds);return ds(st),st

def witness_certificate(A,B,s,t,direction):
    """Squared distance lower/upper with exact rational arithmetic."""
    a,b=map(vec,A);c,d=map(vec,B);n=vec(direction);s=clamp(F(float(s)));t=clamp(F(float(t)))
    v=sub(add(a,mul(sub(b,a),s)),add(c,mul(sub(d,c),t)));upper=dot(v,v)
    gap=max(F(0),min(dot(c,n),dot(d,n))-max(dot(a,n),dot(b,n)));nn=dot(n,n)
    return (gap*gap/nn if nn else F(0)),upper

def approximate(A,B):
    a,b=A;c,d=B;x=b-a;y=d-c;w=a-c;xx=x@x;yy=y@y;xy=x@y;det=xx*yy-xy*xy
    def cl(v):return float(np.clip(v,0,1))
    pairs=[(0.,cl(y@w/yy) if yy else 0.),(1.,cl(y@(w+x)/yy) if yy else 0.),(cl(-x@w/xx) if xx else 0.,0.),(cl(x@(y-w)/xx) if xx else 0.,1.)]
    if det>1e-28:
        s=(xy*(y@w)-yy*(x@w))/det;t=(xx*(y@w)-xy*(x@w))/det
        if 0<=s<=1 and 0<=t<=1:pairs.append((s,t))
    s,t=min(pairs,key=lambda st:np.sum((w+st[0]*x-st[1]*y)**2));return s,t,-(w+s*x-t*y)

def classify(A,B,radius):
    """Exact witness filter, then exact active-set fallback if inconclusive."""
    A=np.asarray(A,dtype=float);B=np.asarray(B,dtype=float)
    if A.shape!=(2,3) or B.shape!=(2,3) or not np.all(np.isfinite([A,B])) or not math.isfinite(radius) or radius<0:
        raise ValueError('invalid segment or radius')
    r=F(float(radius))**2
    with np.errstate(over='ignore',invalid='ignore',divide='ignore',under='ignore'):
        s,t,n=approximate(A,B)
    if np.all(np.isfinite([s,t])) and np.all(np.isfinite(n)):
        l,u=witness_certificate(A,B,s,t,n)
        if l>r:return 'safe',False
        if u<r:return 'collision',False
    d,_=exact_segments(A,B)
    return ('safe' if d>r else 'collision' if d<r else 'contact'),True

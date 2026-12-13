"""Rational outward-rounded FK / Hermite tube for affine Panda joint paths.
Seven revolute joints + fixed flange; exact decimal URDF origin parameters.
Only segment proxy geometry, no verified real collision mesh.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import factorial
from geometry import dot
from sweep import direction,gap,value
S=1<<55

def iv(x):
    x=F(x)*S;return (x.numerator//x.denominator,-((-x.numerator)//x.denominator))
def add(a,b):return (a[0]+b[0],a[1]+b[1])
def neg(a):return (-a[1],-a[0])
def mul(a,b):
    p=[x*y for x in a for y in b];return (min(p)//S,-((-max(p))//S))
def isum(xs):
    a=(0,0)
    for x in xs:a=add(a,x)
    return a
def matmul(a,b):return [[isum(mul(x,y) for x,y in zip(r,c)) for c in zip(*b)] for r in a]
def mv(a,b):return [isum(mul(x,y) for x,y in zip(r,b)) for r in a]
def va(a,b):return [add(x,y) for x,y in zip(a,b)]
def ma(a,b):return [va(x,y) for x,y in zip(a,b)]
def ms(a,x):return [[mul(t,x) for t in r] for r in a]
def scale(a,x):return [mul(v,iv(x)) for v in a]
def mid(a):return F(a[0]+a[1],2*S)
def rad(a):return F(a[1]-a[0],2*S)
def centers(a):return tuple(map(mid,a))
def err(a):return sum(map(rad,a))
Z=iv(0);O=iv(1);I=[[iv(int(i==j)) for j in range(3)] for i in range(3)]
K=[[Z,iv(-1),Z],[O,Z,Z],[Z,Z,Z]]

@lru_cache(maxsize=8192)
def trig(x):
    # Polynomial of degree 47, remainder by bounded 48th derivative.
    x=F(x);assert abs(x)<=4
    x2=x*x;c=F(1);s=x;ct=c;st=s
    for k in range(1,24):
        ct*=-x2/F((2*k-1)*(2*k));st*=-x2/F((2*k)*(2*k+1));c+=ct;s+=st
    e=abs(x)**48/F(factorial(48))
    return (iv(c-e)[0],iv(c+e)[1]),(iv(s-e)[0],iv(s+e)[1])
def rx(x):
    c,s=trig(x);return [[O,Z,Z],[Z,c,neg(s)],[Z,s,c]]
def rz(x):
    c,s=trig(x);return [[c,neg(s),Z],[s,c,Z],[Z,Z,O]]
OFF=tuple(tuple(map(F,t)) for t in [('0','0','.333'),('0','0','0'),('0','-.316','0'),('.0825','0','0'),('-.0825','.384','0'),('0','0','0'),('.088','0','0'),('0','0','.107')])
RPY=tuple(map(F,['0','-1.57079632679','1.57079632679','1.57079632679','-1.57079632679','1.57079632679','1.57079632679','0']))
FIX=[rx(x) for x in RPY];OFFI=[list(map(iv,t)) for t in OFF]
LOW=tuple(map(F,['-2.8973','-1.7628','-2.8973','-3.0718','-2.8973','-.0175','-2.8973','0']))
HIGH=tuple(map(F,['2.8973','1.7628','2.8973','.0175','2.8973','3.7525','2.8973','0']))
class Model:
    def __init__(self,q,dq,i,j,A,B):
        self.q=tuple(map(F,q));self.dq=tuple(map(F,dq));self.i=i;self.j=j;self.A=tuple(tuple(map(F,p)) for p in A);self.B=tuple(tuple(map(F,p)) for p in B)
        if not (0<=i<j<8 and len(self.q)==len(self.dq)==8 and len(self.A)==len(self.B)==2 and all(len(p)==3 for p in self.A+self.B) and all(l<=x<=u and l<=x+d<=u for x,d,l,u in zip(self.q,self.dq,LOW,HIGH))):raise ValueError("invalid model or joint limits")
        self.bi=[list(map(iv,p)) for p in self.B];w=F(0);m=F(0)
        for k in range(i+1,j+1):m+=sum(map(abs,OFF[k]))*w**4;w+=abs(self.dq[k])
        self.M=[m+sum(map(abs,p))*w**4 for p in self.B];self.cache={}
    def state(self,t):
        if t in self.cache:return self.cache[t]
        R=I;D=[[Z]*3 for _ in range(3)];p=[Z]*3;v=[Z]*3
        for k in range(self.i+1,self.j+1):
            p=va(p,mv(R,OFFI[k]));v=va(v,mv(D,OFFI[k]));M=matmul(FIX[k],rz(self.q[k]+self.dq[k]*t))
            D=ma(matmul(D,M),ms(matmul(matmul(R,M),K),iv(self.dq[k])));R=matmul(R,M)
        res=[(va(p,mv(R,b)),va(v,mv(D,b))) for b in self.bi];self.cache[t]=res;return res
    def tube(self,l,u):
        a,b=self.state(l),self.state(u);h=u-l;c=[[p]*4 for p in self.A];e=[]
        for k,((p,v),(q,w)) in enumerate(zip(a,b)):
            ci=[p,va(p,scale(v,h/3)),va(q,scale(w,-h/3)),q];c.append([centers(x) for x in ci]);e.append(max(map(err,ci))+self.M[k]*h**4/384)
        return c,max(e)
    def midpoint(self,t):
        state=self.state(t);p=[centers(v[0]) for v in state];e=max(err(v[0]) for v in state);return list(self.A)+p,e

def solve(model,radius,cap=2000):
    radius=F(radius)
    if radius<0 or cap<1:raise ValueError("invalid radius or budget")
    stack=[(F(0),F(1))];leaves=[];n=0;unknown=False
    while stack:
        if n>=cap:return 'unknown',n,[]
        l,u=stack.pop();m=(l+u)/2;n+=1
        c,e=model.tube(l,u);p,em=model.midpoint(m);ds,dr=direction(p[:2],p[2:])
        if radius>em and ds<(radius-em)**2:return 'collision',n,[(m,m,None)]
        g=gap(c,dr,'relative')
        if g>0 and g*g>(radius+e)**2*dot(dr,dr):leaves.append((l,u,dr));continue
        if u-l<=F(1,2**18):unknown=True;continue
        stack.extend([(m,u),(l,m)])
    return ('unknown',n,[]) if unknown else ('safe',n,leaves)

def replay(model,r,status,leaves):
    if status=='collision':
        p,e=model.midpoint(leaves[0][0]);d,_=direction(p[:2],p[2:]);return r>e and d<(r-e)**2
    if status!='safe':return False
    last=F(0)
    for l,u,n in sorted(leaves):
        if l!=last or u<=l:return False
        c,e=model.tube(l,u);pa=[[dot(v,n) for v in a] for a in c];g=min(pa[b][k]-pa[a][k] for a in (0,1) for b in (2,3) for k in range(4))
        if not(g>0 and g*g>(r+e)**2*dot(n,n)):return False
        last=u
    return last==1

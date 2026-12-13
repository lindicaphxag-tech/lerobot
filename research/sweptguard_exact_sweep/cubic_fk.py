"""Exact dyadic FK tube for rational cubic joint Bezier curves.
Local bounds use the Bell polynomial of cumulative angular derivatives.
"""
from fractions import Fraction as F
from fk_tube import Model, LOW,HIGH,OFF,OFFI,FIX,I,Z,K,iv,rz,matmul,mv,ma,ms,va,scale,centers,err

def qstate(c,t):
    s=1-t
    q=[s**3*a+3*s*s*t*b+3*s*t*t*d+t**3*e for a,b,d,e in zip(*c)]
    v=[3*(s*s*(b-a)+2*s*t*(d-b)+t*t*(e-d)) for a,b,d,e in zip(*c)]
    a=[6*(s*(d-2*b+p)+t*(e-2*d+b)) for p,b,d,e in zip(*c)]
    j=[6*(e-3*d+3*b-p) for p,b,d,e in zip(*c)]
    return q,v,a,j

def local_derivative_bounds(c,l,u):
    _,v,a,j=qstate(c,l);_,w,b,_=qstate(c,u);h=u-l
    return ([max(abs(x),abs(x+h*z/2),abs(y)) for x,y,z in zip(v,w,a)], [max(abs(x),abs(y)) for x,y in zip(a,b)],list(map(abs,j)))

def bell4(w,a,j):return w**4+6*w*w*a+3*a*a+4*w*j

class CubicModel(Model):
    def __init__(self,c,i,j,A,B,local=True):
        self.c=tuple(tuple(map(F,x)) for x in c)
        if len(self.c)!=4 or any(len(x)!=8 for x in self.c) or any(not(l<=x<=u) for p in self.c for x,l,u in zip(p,LOW,HIGH)):raise ValueError('invalid cubic controls or joint limits')
        super().__init__(self.c[0],[y-x for x,y in zip(self.c[0],self.c[-1])],i,j,A,B)
        self.local=local;self.global_M=self.bound(F(0),F(1))
    def bound(self,l,u):
        W,A,J=local_derivative_bounds(self.c,l,u);w=a=j=m=F(0)
        for k in range(self.i+1,self.j+1):
            m+=sum(map(abs,OFF[k]))*bell4(w,a,j);w+=W[k];a+=A[k];j+=J[k]
        return [m+sum(map(abs,p))*bell4(w,a,j) for p in self.B]
    def state(self,t):
        if t in self.cache:return self.cache[t]
        q,d,_,_=qstate(self.c,t);R=I;D=[[Z]*3 for _ in range(3)];p=[Z]*3;v=[Z]*3
        for k in range(self.i+1,self.j+1):
            p=va(p,mv(R,OFFI[k]));v=va(v,mv(D,OFFI[k]));M=matmul(FIX[k],rz(q[k]))
            D=ma(matmul(D,M),ms(matmul(matmul(R,M),K),iv(d[k])));R=matmul(R,M)
        res=[(va(p,mv(R,b)),va(v,mv(D,b))) for b in self.bi];self.cache[t]=res;return res
    def tube(self,l,u):
        a,b=self.state(l),self.state(u);h=u-l;c=[[p]*4 for p in self.A];e=[]
        M=self.bound(l,u) if self.local else self.global_M
        for k,((p,v),(q,w)) in enumerate(zip(a,b)):
            ci=[p,va(p,scale(v,h/3)),va(q,scale(w,-h/3)),q];c.append([centers(x) for x in ci]);e.append(max(map(err,ci))+M[k]*h**4/384)
        return c,max(e)

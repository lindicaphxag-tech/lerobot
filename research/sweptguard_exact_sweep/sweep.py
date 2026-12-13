"""Exact continuous distance certificate for cubic Bernstein segment endpoints."""
from fractions import Fraction as F
from geometry import exact_segments,sub,add,mul,dot
from itertools import product

def split(c):
    rows=[c]
    while len(rows[-1])>1:
        q=rows[-1];rows.append([mul(add(a,b),F(1,2)) for a,b in zip(q,q[1:])])
    return [r[0] for r in rows],[r[-1] for r in rows[::-1]]

def value(c,t):
    s=1-t;weights=[s**3,3*s*s*t,3*s*t*t,t**3]
    return tuple(sum(a[k]*w for a,w in zip(c,weights)) for k in range(3))

def direction(A,B):
    ds,(s,t)=exact_segments(A,B)
    a=add(A[0],mul(sub(A[1],A[0]),s));b=add(B[0],mul(sub(B[1],B[0]),t))
    return ds,sub(b,a)

def gap(c,n,mode):
    if mode=='world':return min(dot(v,n) for b in c[2:] for v in b)-max(dot(v,n) for a in c[:2] for v in a)
    return min(dot(sub(b[k],a[k]),n) for a,b in product(c[:2],c[2:]) for k in range(4))

def certify(c,radius,mode='relative',cap=2000,depth=18):
    rsq=radius**2;stack=[(F(0),F(1),c,0)];leaves=[];nodes=0;unknown=False
    while stack:
        if nodes>=cap:return 'unknown',nodes,[]
        l,u,ctrl,k=stack.pop();m=(l+u)/2;nodes+=1
        halves=[split(a) for a in ctrl];pts=[a[0][-1] for a in halves];ds,n=direction(pts[:2],pts[2:])
        if ds<=rsq:return ('contact' if ds==rsq else 'collision'),nodes,[(m,m,None)]
        g=gap(ctrl,n,mode)
        if g>0 and g*g>rsq*dot(n,n):leaves.append((l,u,n));continue
        if k>=depth:unknown=True;continue
        stack.extend([(m,u,[a[1] for a in halves],k+1),(l,m,[a[0] for a in halves],k+1)])
    return ('unknown' if unknown else 'safe'),nodes,leaves

def derivative(c,t):
    s=1-t;return tuple(3*sum((c[j+1][k]-c[j][k])*w for j,w in enumerate([s*s,2*s*t,t*t])) for k in range(3))

def replay(c,radius,status,leaves):
    """Independent subcurve construction using endpoint values and derivatives."""
    if status in ('collision','contact'):
        t=leaves[0][0];pts=[value(a,t) for a in c];ds,_=exact_segments(pts[:2],pts[2:]);return ds<radius**2 if status=='collision' else ds==radius**2
    if status!='safe':return False
    leaves=sorted(leaves);end=F(0)
    for l,u,n in leaves:
        if l!=end or u<=l:return False
        end=u;d=(u-l)/3;local=[]
        for a in c:
            p=value(a,l);q=value(a,u);local.append([p,add(p,mul(derivative(a,l),d)),sub(q,mul(derivative(a,u),d)),q])
        # independent check: projected cubic differences, not search function
        pa=[[dot(v,n) for v in a] for a in local];g=min(pa[b][k]-pa[a][k] for a in [0,1] for b in [2,3] for k in range(4))
        if not(g>0 and g*g>radius**2*dot(n,n)):return False
    return end==1

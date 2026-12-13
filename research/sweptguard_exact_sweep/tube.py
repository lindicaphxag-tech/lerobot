"""Transfer strict clearance/collision witnesses through bounded geometry error.
The caller supplies valid uniform endpoint error bounds; this module does not
certify trigonometric FK approximation errors.
"""
from fractions import Fraction as F
from sweep import certify, replay

def robust_certify(c,radius,epsA,epsB,cap=700):
    radius,epsA,epsB=map(F,(radius,epsA,epsB))
    if min(radius,epsA,epsB)<0:raise ValueError('negative radius or error')
    e=epsA+epsB
    s,n,leaves=certify(c,radius+e,cap=cap)
    if s=='safe':return 'safe',n,leaves
    if radius>e:
        t,m,proof=certify(c,radius-e,cap=cap)
        if t=='collision':return 'collision',n+m,proof
        n+=m
    return 'unknown',n,[]

def robust_replay(c,radius,epsA,epsB,status,leaves):
    radius,epsA,epsB=map(F,(radius,epsA,epsB))
    if min(radius,epsA,epsB)<0:return False
    e=epsA+epsB
    if status=='safe':return replay(c,radius+e,'safe',leaves)
    if status=='collision' and radius>e:return replay(c,radius-e,'collision',leaves)
    return False

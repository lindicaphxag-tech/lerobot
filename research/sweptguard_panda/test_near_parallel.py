import numpy as np
from panda_guard import segment_witness, Pair

def test_near_parallel_witness_is_not_lower_bound():
    a=np.array([[0.,0,0],[1,0,0]])
    b=np.array([[0.,1e-9,0],[1,-1e-9,0]])
    x,y=segment_witness(*a,*b)
    d=np.linalg.norm(y-x);n=(y-x)/d
    assert d>5e-10
    assert max(0.,np.min(b@n)-np.max(a@n))==0
    # Test actual production-candidate method with fixed geometry.
    p=Pair.__new__(Pair);p.A=a;p.B=b;p.world_speed=0.;p.global_speed=0.;p.rel_speed=0.;p.W=np.zeros(8);p.Acc=np.zeros(8);p.i=0;p.j=1
    p.geom=lambda t:(b,np.zeros_like(b))
    for mode in ['world','relative','directional']:
        lb,ub=p.lower(0.,1.,mode)
        assert lb<=0 and ub>=d
if __name__=='__main__':test_near_parallel_witness_is_not_lower_bound()

import unittest
from deca import Contract,Event,Trace,compare_traces,ddmin,dependency_aware_reduce,audit_execution

def contract(names=("j1","j2"),signs=(1,1),offsets=(0.,0.),**kw):
    fields=dict(frame="base",position_unit="m",angle_unit="rad",joint_names=names,joint_signs=signs,joint_offsets=offsets,control_hz=50.,interpolation="linear",gripper_convention="open_positive",provenance={"robot_description":"KNOWN","controller_config":"KNOWN"})
    fields.update(kw); return Contract(**fields)

class TestContract(unittest.TestCase):
    def test_joint_order_remap(self): self.assertEqual(contract().remap_joint_vector((1.,2.),contract(names=("j2","j1"))),(2.,1.))
    def test_sign_and_offset_remap(self): self.assertEqual(contract().remap_joint_vector((1.,2.),contract(signs=(-1,1),offsets=(.5,0.))),(-.5,2.))
    def test_unknown_fails_closed(self):
        a=contract(frame=None); self.assertEqual(a.compatibility(contract())[0],"UNKNOWN")
        with self.assertRaises(ValueError): a.remap_joint_vector((1.,2.),contract())
    def test_mismatch_incompatible(self): self.assertEqual(contract().compatibility(contract(frame="world"))[0],"INCOMPATIBLE")
    def test_duplicate_names_invalid(self): self.assertIn("duplicate_joint_names",contract(names=("x","x")).validate())

    def test_conflicting_provenance_fails_closed(self):
        a=contract(provenance={"robot_description":"CONFLICT"})
        self.assertEqual(a.compatibility(contract())[0],"INCOMPATIBLE")
    def test_vector_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            contract().remap_joint_vector((1.0,),contract())

class TestTrace(unittest.TestCase):
    def test_joint_order_difference_is_normalized(self):
        ca, cb = contract(), contract(names=("j2", "j1"))
        a = Trace((0.,), ((1., 2.),), ((.1, .2),))
        b = Trace((0.,), ((2., 1.),), ((.2, .1),))
        self.assertEqual(audit_execution(ca, a, cb, b)["status"], "EQUIVALENT")
    def test_frame_mismatch_fails_closed(self):
        a = Trace((0.,), ((1., 2.),), ((.1, .2),))
        self.assertEqual(audit_execution(contract(), a, contract(frame="world"), a)["status"], "INCOMPATIBLE")
    def test_equal(self):
        t=Trace((0.,1.),((0.,),(1.,)),((.1,),(.2,)),(Event(1.,"grasp",True),))
        self.assertEqual(compare_traces(t,t)["status"],"EQUIVALENT")
    def test_time_shift_not_warped(self):
        a=Trace((0.,1.),((0.,),(1.,)),((.1,),(.2,))); b=Trace((.1,1.1),((0.,),(1.,)),((.1,),(.2,)))
        self.assertEqual(compare_traces(a,b)["status"],"DIFFERENT")
    def test_nonmonotonic_invalid(self):
        t=Trace((0.,0.),((0.,),(1.,)),((0.,),(1.,)))
        self.assertEqual(compare_traces(t,t)["status"],"INVALID")
    def test_event_timestamp_uses_bounded_tolerance(self):
        a=Trace((0.,),((0.,),),((0.,),),(Event(.5,"done",True),)); b=Trace((0.,),((0.,),),((0.,),),(Event(.5000001,"done",True),))
        self.assertEqual(compare_traces(a,b,time_tolerance=1e-5)["status"],"EQUIVALENT")
    def test_event_difference(self):
        a=Trace((0.,),((0.,),),((0.,),),(Event(0.,"done",True),)); b=Trace((0.,),((0.,),),((0.,),),(Event(0.,"done",False),))
        self.assertFalse(compare_traces(a,b)["events_equal"])

class TestReduction(unittest.TestCase):
    def test_ddmin(self): self.assertEqual(set(ddmin(list("abcdef"),lambda xs:"c" in xs and "e" in xs)),set("ce"))
    def test_dependency_reduction(self):
        items=["setup","move","grasp","release"]; deps={"move":{"setup"},"grasp":{"move"},"release":{"grasp"}}
        self.assertEqual(dependency_aware_reduce(items,deps,lambda xs:"grasp" in xs and "move" in xs),["setup","move","grasp"])

if __name__=="__main__": unittest.main()

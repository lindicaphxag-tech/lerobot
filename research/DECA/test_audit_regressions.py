import unittest
from deca import Trace, audit_execution, compare_traces
from test_deca import contract

class AuditRegressions(unittest.TestCase):
    def test_missing_provenance_is_unknown(self):
        a = contract(provenance={})
        self.assertEqual(a.compatibility(a)[0], "UNKNOWN")
    def test_empty_trace_is_invalid(self):
        t = Trace((), (), ())
        self.assertEqual(compare_traces(t,t)["status"], "INVALID")
    def test_nonfinite_tolerance_cannot_certify(self):
        a = Trace((0.,), ((0.,),), ((0.,),))
        b = Trace((100.,), ((100.,),), ((100.,),))
        self.assertEqual(compare_traces(a,b,time_tolerance=float("inf"),value_tolerance=float("inf"))["status"],"INVALID")
    def test_wrong_source_dimensions_invalid(self):
        a = Trace((0.,), ((0.,),), ((0.,),))
        b = Trace((0.,), ((0.,0.),), ((0.,0.),))
        self.assertEqual(audit_execution(contract(),a,contract(),b)["status"],"INVALID")
    def test_nonfinite_direct_vector_rejected(self):
        with self.assertRaises(ValueError):
            contract().remap_joint_vector((float("inf"),0.),contract())
    def test_empty_joint_set_rejected(self):
        a = contract(names=(), signs=(), offsets=())
        self.assertIn("empty_joint_names", a.validate())
    def test_delta_actions_do_not_apply_position_offsets(self):
        a = contract(action_semantics="delta_position")
        b = contract(signs=(-1,1), offsets=(.5,2.), action_semantics="delta_position")
        self.assertEqual(a.remap_action_vector((.25,.5), b),(-.25,.5))
        ta=Trace((0.,), ((1.,2.),), ((.25,.5),))
        tb=Trace((0.,), (a.remap_joint_vector(ta.states[0],b),), ((-.25,.5),))
        self.assertEqual(audit_execution(a,ta,b,tb)["status"],"EQUIVALENT")
    def test_absolute_and_delta_contracts_incompatible(self):
        self.assertEqual(contract().compatibility(contract(action_semantics="delta_position"))[0],"INCOMPATIBLE")

"""DECA deeper experiment: fault injection + baseline comparison + reducer comparison."""
import json, math, random, statistics, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deca import Contract, Trace, Event, compare_traces, audit_execution, ddmin, dependency_aware_reduce

JOINTS = ('shoulder', 'elbow', 'wrist', 'gripper')


def make_pair(rng):
    A = Contract(frame='base', position_unit='m', angle_unit='rad', joint_names=JOINTS,
                 joint_signs=(1, 1, 1, 1), joint_offsets=(0.0, 0.0, 0.0, 0.0),
                 control_hz=50.0, interpolation='linear', gripper_convention='open=1', provenance={"experiment_contract": "KNOWN"})
    perm = list(JOINTS); rng.shuffle(perm)
    signs = tuple(rng.choice((-1, 1)) for _ in JOINTS)
    offs = tuple(round(rng.uniform(-0.5, 0.5), 3) for _ in JOINTS)
    B = Contract(frame='base', position_unit='m', angle_unit='rad', joint_names=tuple(perm),
                 joint_signs=signs, joint_offsets=offs, control_hz=50.0, interpolation='linear',
                 gripper_convention='open=1', provenance={"experiment_contract": "KNOWN"})
    return A, B


def make_trace(A, B, rng, T=60):
    dt = 0.02
    times = [round(i * dt, 6) for i in range(T)]
    # joint trajectories are deliberately similar in shape (sin) -> swap faults are subtle
    states = []
    actions = []
    for i in range(T):
        row = []
        for j in range(4):
            amp, phase = 1.0 + 0.05 * j, 0.07 * j
            row.append(amp * math.sin(0.05 * i + phase) + 0.02 * j)
        states.append(tuple(row))
        actions.append(tuple(0.01 * math.cos(0.05 * i + 0.07 * j) for j in range(4)))
    ev = (Event(t=0.4, kind='grasp', value=1), Event(t=0.8, kind='release', value=0))
    ta = Trace(tuple(times), tuple(states), tuple(actions), ev)
    b_states = tuple(A.remap_joint_vector(r, B) for r in states)
    b_actions = tuple(A.remap_joint_vector(r, B) for r in actions)
    tb = Trace(tuple(times), b_states, b_actions, ev)
    return ta, tb


def mutate(tb, fault, rng, B=None):
    times = list(tb.times); states = [list(r) for r in tb.states]; actions = [list(r) for r in tb.actions]
    events = list(tb.events); T = len(times)
    if fault == 'clean':
        pass
    elif fault == 'sign_flip':
        j = rng.randrange(4)
        for i in range(T): states[i][j] = -states[i][j]; actions[i][j] = -actions[i][j]
    elif fault == 'offset_step':
        j = rng.randrange(4)
        for i in range(T): states[i][j] += 0.2
    elif fault == 'scale_deg':
        for i in range(T): states[i] = [v * 57.29578 for v in states[i]]
    elif fault == 'joint_swap':
        a, b = rng.sample(range(4), 2)
        for i in range(T): states[i][a], states[i][b] = states[i][b], states[i][a]
    elif fault == 'time_shift':
        times = [t + 0.02 for t in times]
    elif fault == 'event_delay':
        e = events[-1]; events[-1] = Event(e.t + 0.05, e.kind, e.value)
    elif fault == 'drop_event':
        events = events[:-1]
    elif fault == 'tiny_noise':
        for i in range(T): states[i] = [v + rng.gauss(0, 1e-8) for v in states[i]]
    elif fault == 'truncate':
        times = times[:-3]; states = states[:-3]; actions = actions[:-3]
    return Trace(tuple(times), tuple(map(tuple, states)), tuple(map(tuple, actions)), tuple(events))


def rmse(xs, ys):
    n = min(len(xs), len(ys)); s = 0.0; c = 0
    for i in range(n):
        for a, b in zip(xs[i], ys[i]): s += (a - b) ** 2; c += 1
    return math.sqrt(s / c) if c else 0.0


def dtw(xs, ys):
    n, m = len(xs), len(ys); INF = float('inf')
    prev = [INF] * (m + 1); prev[0] = 0.0
    for i in range(1, n + 1):
        cur = [INF] * (m + 1)
        for j in range(1, m + 1):
            d = sum((a - b) ** 2 for a, b in zip(xs[i-1], ys[j-1])) ** 0.5
            cur[j] = d + min(prev[j], cur[j-1], prev[j-1])
        prev = cur
    return prev[m] / max(n, m)


def main():
    rng = random.Random(20261218)
    faults = ['clean', 'sign_flip', 'offset_step', 'scale_deg', 'joint_swap', 'time_shift', 'event_delay', 'drop_event', 'tiny_noise', 'truncate']
    N = 80; tol = 1e-3
    out = {}
    for fault in faults:
        det = {'deca': 0, 'raw_rmse': 0, 'dtw': 0, 'bounded_time_raw': 0, 'raw_rmse_paired': 0}
        _rmse_seen = []; _rmse_paired = []
        for _ in range(N):
            A, B = make_pair(rng); ta, tb = make_trace(A, B, rng)
            tf = mutate(tb, fault, rng, B)
            r = audit_execution(A, ta, B, tf)
            det['deca'] += (r['status'] != 'EQUIVALENT')
            _rmse_seen.append(rmse(ta.states, tf.states))
            det['raw_rmse'] += (rmse(ta.states, tf.states) > tol)
            _rp = rmse(tb.states, tf.states); _rmse_paired.append(_rp)
            det['raw_rmse_paired'] += (_rp > tol)
            det['dtw'] += (dtw(ta.states, tf.states) > tol)
            det['bounded_time_raw'] += (compare_traces(ta, tf)['status'] != 'EQUIVALENT')
        out[fault] = {k: round(v / N, 3) for k, v in det.items()}
        out[fault]['raw_rmse_median'] = round(statistics.median(_rmse_seen), 6)
        out[fault]['raw_rmse_paired_median'] = round(statistics.median(_rmse_paired), 8)
    # reducer comparison on a deterministic failing-sequence predicate
    red = {}
    steps = list(range(60))
    def fails(sub):
        return len(sub) > 1 and any(s % 7 == 3 for s in sub)
    deps = {s: ({s-1} if s > 0 else set()) for s in range(60)}
    a = ddmin(steps, fails); b = dependency_aware_reduce(steps, deps, fails)
    red = {'ddmin_len': len(a), 'dep_reduce_len': len(b)}
    out['reducer'] = red
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_fault_injection.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

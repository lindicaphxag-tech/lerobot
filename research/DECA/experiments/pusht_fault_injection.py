"""DECA fault injection on real LeRobot PushT simulator trajectories (gym_pusht)."""
import json, math, random, statistics, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import gymnasium as gym
import gym_pusht  # noqa: F401  (registers gym_pusht/PushT-v0)
from deca import Contract, Trace, Event, compare_traces, audit_execution

NAMES = ('agent_x', 'agent_y', 'block_x', 'block_y', 'block_theta')


def make_contracts(rng):
    A = Contract(frame='world', position_unit='px', angle_unit='rad', joint_names=NAMES,
                 joint_signs=(1, 1, 1, 1, 1), joint_offsets=(0.0,) * 5, control_hz=10.0,
                 interpolation='linear', gripper_convention='none', provenance={"experiment_contract": "KNOWN"})
    perm = list(NAMES); rng.shuffle(perm)
    signs = tuple(rng.choice((-1, 1)) for _ in NAMES)
    offs = tuple(round(rng.uniform(-3.0, 3.0), 2) for _ in NAMES)
    B = Contract(frame='world', position_unit='px', angle_unit='rad', joint_names=tuple(perm),
                 joint_signs=signs, joint_offsets=offs, control_hz=10.0,
                 interpolation='linear', gripper_convention='none', provenance={"experiment_contract": "KNOWN"})
    return A, B


def collect_episode(env, seed, T=60):
    obs, _ = env.reset(seed=seed)
    np.random.seed(seed)
    states, actions = [], []
    for t in range(T):
        states.append(tuple(float(x) for x in obs))
        a = env.action_space.sample()
        actions.append((float(a[0]), float(a[1]), 0.0, 0.0, 0.0))
        obs, r, term, trunc, info = env.step(a)
        if term or trunc: break
    times = tuple(0.1 * i for i in range(len(states)))
    ev = (Event(t=0.1, kind='start', value=1), Event(t=round(0.1 * (len(states) - 1), 2), kind='end', value=0))
    return Trace(times, tuple(states), tuple(actions), ev)


def encode(trace, A, B):
    return Trace(trace.times,
                 tuple(A.remap_joint_vector(r, B) for r in trace.states),
                 tuple(A.remap_joint_vector(r, B) for r in trace.actions), trace.events)


def mutate(tb, fault, rng):
    times = list(tb.times); states = [list(r) for r in tb.states]; actions = [list(r) for r in tb.actions]
    events = list(tb.events); T = len(times)
    if fault == 'clean': pass
    elif fault == 'sign_flip':
        j = rng.randrange(4)
        for i in range(T): states[i][j] = -states[i][j]
    elif fault == 'offset_step':
        j = rng.randrange(4)
        for i in range(T): states[i][j] += 1.5
    elif fault == 'scale_deg':
        for i in range(T): states[i][4] = states[i][4] * 57.29578
    elif fault == 'joint_swap':
        a, b = rng.sample(range(4), 2)
        for i in range(T): states[i][a], states[i][b] = states[i][b], states[i][a]
    elif fault == 'time_shift':
        times = [t + 0.1 for t in times]
    elif fault == 'event_delay':
        e = events[-1]; events[-1] = Event(e.t + 0.05, e.kind, e.value)
    elif fault == 'drop_event':
        events = events[:-1]
    elif fault == 'truncate':
        times = times[:-3]; states = states[:-3]; actions = actions[:-3]
    elif fault == 'tiny_noise':
        for i in range(T): states[i] = [v + rng.gauss(0, 1e-8) for v in states[i]]
    return Trace(tuple(times), tuple(map(tuple, states)), tuple(map(tuple, actions)), tuple(events))


def rmse(a, b):
    n = min(len(a), len(b)); s = 0.0; c = 0
    for i in range(n):
        for x, y in zip(a[i], b[i]): s += (x - y) ** 2; c += 1
    return math.sqrt(s / c) if c else 0.0


def main():
    env = gym.make('gym_pusht/PushT-v0', render_mode=None)
    rng = random.Random(20261218)
    faults = ['clean', 'sign_flip', 'offset_step', 'scale_deg', 'joint_swap', 'time_shift', 'event_delay', 'drop_event', 'truncate', 'tiny_noise']
    N_EP = 20; tol = 1e-3
    out = {}
    for fault in faults:
        det = {'deca': 0, 'raw_rmse': 0, 'raw_rmse_paired': 0}; rms = []
        for ep in range(N_EP):
            A, B = make_contracts(rng)
            ta = collect_episode(env, seed=1000 + ep)
            tb = encode(ta, A, B)
            tf = mutate(tb, fault, rng)
            r = audit_execution(A, ta, B, tf)
            det['deca'] += (r['status'] != 'EQUIVALENT')
            det['raw_rmse'] += (rmse(ta.states, tf.states) > tol)
            _p = rmse(tb.states, tf.states); rms.append(_p)
            det['raw_rmse_paired'] += (_p > tol)
        out[fault] = {k: round(v / N_EP, 3) for k, v in det.items()}
        out[fault]['paired_rmse_median'] = round(statistics.median(rms), 6)
    env.close()
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_pusht_fault_injection.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

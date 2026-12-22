"""Seeded, episode-paired observations. These are synthetic logging faults, not a policy test."""

import hashlib
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pusht_fault_injection import (
    make_contracts,
    collect_episode,
    encode,
    mutate,
    rmse,
    gym,
)
from deca import audit_execution


def perturb(trace, fault, rng):
    if fault == "action_spike":
        rows = list(trace.actions)
        mid = len(rows) // 2
        rows[mid] = (rows[mid][0] + 1.0,) + rows[mid][1:]
        return replace(trace, actions=tuple(rows))
    return mutate(trace, fault, rng)


def main():
    env = gym.make("gym_pusht/PushT-v0", render_mode=None)
    modes = [
        "clean",
        "tiny_noise",
        "sign_flip",
        "offset_step",
        "scale_deg",
        "joint_swap",
        "time_shift",
        "event_delay",
        "drop_event",
        "truncate",
        "action_spike",
    ]
    totals = {k: dict(detected=0, state_rmse=0, state_or_action_rmse=0) for k in modes}
    episodes = []
    for seed in range(1000, 1200):
        env.action_space.seed(seed + 10000)
        ref = collect_episode(env, seed)
        a, b = make_contracts(random.Random(seed))
        record = dict(
            seed=seed,
            n=len(ref.states),
            sha256=hashlib.sha256(repr(ref).encode()).hexdigest(),
            flags={},
        )
        for fault in modes:
            # Inject before permutation so column 4 is always the block angle.
            alt = perturb(ref, fault, random.Random(seed + 20000))
            result = audit_execution(a, ref, b, encode(alt, a, b))
            assert result["status"] in {"DIFFERENT", "EQUIVALENT"}, result
            state = rmse(ref.states, alt.states) > 1e-6
            action = (
                rmse([r[:2] for r in ref.actions], [r[:2] for r in alt.actions]) > 1e-6
            )
            flags = [result["status"] == "DIFFERENT", state, state or action]
            record["flags"][fault] = flags
            for key, value in zip(totals[fault], flags):
                totals[fault][key] += int(value)
        episodes.append(record)
    env.close()
    print(json.dumps(dict(n=len(episodes), totals=totals, episodes=episodes), indent=1))


if __name__ == "__main__":
    main()

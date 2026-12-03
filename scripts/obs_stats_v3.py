"""Measures mean/std of obs v3's body-relative features (SoccerPhysicsEnv._rel_features) on real games and
writes soccer_rl/obs_stats_v3_rel.npz, which SoccerPhysicsEnv(obs="v3") uses to normalize them. The v2 part
of the frame keeps using obs_stats_v2.npz.

    python scripts/obs_stats_v3.py --steps 40000 --procs 4

Frames come from a random policy (presses ~30% of steps) against a random opponent, from both teams'
egocentric views, on random match variants (body shapes and balls differ between them).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from soccer_rl import SoccerPhysicsEnv
from soccer_rl.env import REL_FEATURES, REL_STATS_PATH


def collect(steps, seed):
    env = SoccerPhysicsEnv(obs="v3", frame_skip=2, max_steps=1000, opponent="random", modifiers="random")
    rng = np.random.default_rng(seed)
    frames = []
    try:
        env.reset(seed=seed)
        for _ in range(steps):
            _, _, term, trunc, _ = env.step(int(rng.random() < 0.3))
            if "Ball" in env.state.body_names:
                frames += [env._rel_features(env.state, m, normalize=False) for m in (False, True)]
            if term or trunc:
                env.reset()
    finally:
        env.close()
    return np.stack(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40_000, help="env steps in total")
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.procs) as ex:
        x = np.concatenate(list(ex.map(collect, [args.steps // args.procs] * args.procs, range(args.procs))))
    assert x.shape[1] == REL_FEATURES
    # Robust statistics: a few glitch frames (a goalie far off the pitch during a reload) gave one feature a
    # std of 22 against ~2 for the rest. Median, and half the 16th-84th percentile range (= std for a normal).
    lo, mean, hi = np.percentile(x, [16, 50, 84], axis=0)
    std = (hi - lo) / 2
    std[std < 0.02] = 1.0  # constant features: don't amplify float noise
    np.savez(REL_STATS_PATH, mean=mean.astype(np.float32), std=std.astype(np.float32))
    print(f"{len(x)} frames → {REL_STATS_PATH}")
    print("std range:", float(std.min()), float(std.max()))


if __name__ == "__main__":
    main()

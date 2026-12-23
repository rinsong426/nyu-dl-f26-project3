"""Generate Connect Four positions labelled by the perfect solver (the 'expert' data).

Positions come from games mixing the fast rollout policy and uniform random moves,
stopped after a random number of plies (10..34). For each position we store the
game-theoretic value (+1/0/-1 for the player to move) of every column.
Usage: python -m c4.gen_positions --out data/solver_positions.npz --minutes 25 --workers 2
"""
import argparse
import multiprocessing as mp
import random
import time

import numpy as np

from c4.game import State, new_seed


def random_position(rng, seed_ref, min_ply=10, max_ply=34, p_policy=0.5):
    while True:
        s = State()
        target = rng.randint(min_ply, max_ply)
        while s.moves < target and s.terminal() is None:
            c = s.rollout_move(seed_ref) if rng.random() < p_policy else rng.choice(s.legal())
            s = s.play(c)
        if s.terminal() is None and len(s.legal()) >= 2:
            return s


def worker(args):
    wid, seconds, min_ply, max_ply = args
    rng = random.Random(1000 + wid)
    seed_ref = new_seed(7 + wid)
    out, seen = [], set()
    t0 = time.time()
    while time.time() - t0 < seconds:
        s = random_position(rng, seed_ref, min_ply, max_ply)
        if s.key() in seen:
            continue
        seen.add(s.key())
        out.append((s.cur, s.mask, s.moves, s.move_values()))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/solver_positions.npz")
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min_ply", type=int, default=10)
    ap.add_argument("--max_ply", type=int, default=34)
    a = ap.parse_args()
    with mp.Pool(a.workers) as pool:
        parts = pool.map(worker, [(w, a.minutes * 60, a.min_ply, a.max_ply) for w in range(a.workers)])
    rows, seen = [], set()
    for part in parts:
        for r in part:
            k = r[0] + r[1]
            if k not in seen:
                seen.add(k)
                rows.append(r)
    cur = np.array([r[0] for r in rows], dtype=np.uint64)
    mask = np.array([r[1] for r in rows], dtype=np.uint64)
    moves = np.array([r[2] for r in rows], dtype=np.int16)
    vals = np.stack([r[3] for r in rows]).astype(np.int8)
    np.savez_compressed(a.out, cur=cur, mask=mask, moves=moves, vals=vals)
    print(f"saved {len(rows)} positions to {a.out}")

"""Fresh held-out test set: decision positions (some legal move is a mistake) never seen in training data."""
import multiprocessing as mp, numpy as np, json, sys
from c4.gen_positions import worker
if __name__ == "__main__":
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 4
    d = np.load("data/solver_positions.npz")
    seen = set((d["cur"] + d["mask"]).tolist())
    with mp.Pool(2) as pool:
        parts = pool.map(worker, [(100 + w, minutes * 60, 10, 34) for w in range(2)])
    rows = []
    for p in parts:
        for r in p:
            k = r[0] + r[1]
            v = np.array(r[3]); lg = v > -9; best = v[lg].max()
            if k in seen or (v[lg] == best).all():
                continue
            seen.add(k); rows.append(r)
    np.savez_compressed("data/test_positions.npz", cur=np.array([r[0] for r in rows], np.uint64),
                        mask=np.array([r[1] for r in rows], np.uint64), moves=np.array([r[2] for r in rows], np.int16),
                        vals=np.stack([r[3] for r in rows]).astype(np.int8))
    print("fresh decision test positions:", len(rows))

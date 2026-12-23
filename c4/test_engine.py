import random, time, sys
sys.path.insert(0, '.')
from c4.game import State, W, new_seed
from functools import lru_cache

def brute(s):
    """exact weak value for player to move, plain negamax with memo (only for late positions)."""
    memo = {}
    def neg(s):
        t = s.terminal()
        if t is not None: return t
        k = s.key()
        if k in memo: return memo[k]
        best = -2
        for c in s.legal():
            v = -neg(s.play(c))
            if v > best: best = v
            if best == 1: break
        memo[k] = best
        return best
    return neg(s)

random.seed(0)
ok = bad = 0
for trial in range(300):
    s = State()
    target = random.randint(30, 38)
    while s.moves < target and s.terminal() is None:
        s = s.play(random.choice(s.legal()))
    if s.terminal() is not None: continue
    b = brute(s); v = s.solve()
    mv = s.move_values()
    bmv = [(-brute(s.play(c)) if c in s.legal() else -9) for c in range(W)]
    if b == v and list(mv) == bmv: ok += 1
    else:
        bad += 1; print("MISMATCH", b, v, list(mv), bmv); print(s.render())
print("ok", ok, "bad", bad)

# speed on mid-game positions
def gen(ply):
    while True:
        s = State()
        while s.moves < ply and s.terminal() is None:
            s = s.play(random.choice(s.legal()))
        if s.terminal() is None: return s
for ply in (6, 8, 10, 14, 20):
    t = time.time(); n = 20
    for _ in range(n): gen(ply).move_values()
    print("ply", ply, "move_values avg %.4fs" % ((time.time()-t)/n))

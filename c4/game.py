"""Connect Four state (bitboards) + ctypes bindings to the C engine (solver, rollouts)."""
import ctypes
import os
import subprocess

import numpy as np

W, H = 7, 6
_HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(_HERE, "libc4.so")
if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(os.path.join(_HERE, "c4lib.c")):
    subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", _SO,
                           os.path.join(_HERE, "c4lib.c")])
_lib = ctypes.CDLL(_SO)
u64 = ctypes.c_uint64
_lib.c4_solve_weak.argtypes = [u64, u64, ctypes.c_int]
_lib.c4_solve_weak.restype = ctypes.c_int
_lib.c4_move_values.argtypes = [u64, u64, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
_lib.c4_winning_cols.argtypes = [u64, u64]
_lib.c4_winning_cols.restype = ctypes.c_int
_lib.c4_rollout.argtypes = [u64, u64, ctypes.c_int, ctypes.POINTER(u64), ctypes.c_int]
_lib.c4_rollout.restype = ctypes.c_int
_lib.c4_rollout_mean.argtypes = [u64, u64, ctypes.c_int, ctypes.POINTER(u64), ctypes.c_int, ctypes.c_int]
_lib.c4_rollout_mean.restype = ctypes.c_double
_lib.c4_rollout_move.argtypes = [u64, u64, ctypes.POINTER(u64)]
_lib.c4_rollout_move.restype = ctypes.c_int
_lib.c4_nodes.restype = ctypes.c_longlong

BOTTOM = sum(1 << (c * (H + 1)) for c in range(W))
TOP = sum(1 << (c * (H + 1) + H - 1) for c in range(W))
COL_MASK = [((1 << H) - 1) << (c * (H + 1)) for c in range(W)]


def four_in_row(p):
    """True if bitboard p contains four in a row."""
    for s in (1, H + 1, H, H + 2):  # vertical, horizontal, diag, anti-diag
        m = p & (p >> s)
        if m & (m >> (2 * s)):
            return True
    return False


class State:
    """Player to move owns `cur`. Immutable-style: play() returns a new State."""
    __slots__ = ("cur", "mask", "moves", "winner_last")

    def __init__(self, cur=0, mask=0, moves=0, winner_last=False):
        self.cur, self.mask, self.moves, self.winner_last = cur, mask, moves, winner_last

    def legal(self):
        return [c for c in range(W) if not (self.mask & (1 << (c * (H + 1) + H - 1)))]

    def legal_mask(self):
        return np.array([0 if (self.mask & (1 << (c * (H + 1) + H - 1))) else 1 for c in range(W)], dtype=np.float32)

    def play(self, c):
        move = (self.mask + (1 << (c * (H + 1)))) & COL_MASK[c]
        mover = self.cur | move
        mask = self.mask | move
        # new player to move is the opponent: their stones = mover ^ mask
        return State(mover ^ mask, mask, self.moves + 1, four_in_row(mover))

    def terminal(self):
        """None if not over; otherwise value for the player to move (-1 = previous mover won, 0 = draw)."""
        if self.winner_last:
            return -1.0
        if self.moves >= W * H:
            return 0.0
        return None

    def key(self):
        return self.cur + self.mask

    # ----- engine calls -----
    def solve(self):
        return _lib.c4_solve_weak(self.cur, self.mask, self.moves)

    def move_values(self):
        out = (ctypes.c_int * W)()
        _lib.c4_move_values(self.cur, self.mask, self.moves, out)
        return np.array(list(out), dtype=np.int64)  # -9 = full column

    def winning_cols(self):
        b = _lib.c4_winning_cols(self.cur, self.mask)
        return [c for c in range(W) if b >> c & 1]

    def rollout(self, seed_ref, n=1, heuristic=1):
        return _lib.c4_rollout_mean(self.cur, self.mask, self.moves, ctypes.byref(seed_ref), n, heuristic)

    def rollout_move(self, seed_ref):
        return _lib.c4_rollout_move(self.cur, self.mask, ctypes.byref(seed_ref))

    def planes(self):
        """(2, H, W) float32: [player to move, opponent], row 0 = bottom."""
        x = np.zeros((2, H, W), dtype=np.float32)
        opp = self.cur ^ self.mask
        for c in range(W):
            for r in range(H):
                b = 1 << (c * (H + 1) + r)
                if self.cur & b:
                    x[0, r, c] = 1
                elif opp & b:
                    x[1, r, c] = 1
        return x

    def render(self):
        rows = []
        # stone colour by parity: X moved first
        x_to_move = self.moves % 2 == 0
        opp = self.cur ^ self.mask
        for r in range(H - 1, -1, -1):
            s = ""
            for c in range(W):
                b = 1 << (c * (H + 1) + r)
                if self.cur & b:
                    s += "X" if x_to_move else "O"
                elif opp & b:
                    s += "O" if x_to_move else "X"
                else:
                    s += "."
            rows.append(s)
        return "\n".join(rows)


def from_moves(seq):
    s = State()
    for c in seq:
        s = s.play(int(c))
    return s


def new_seed(x):
    return u64(x * 2654435761 % (1 << 64) or 88172645463325252)


def nodes():
    return _lib.c4_nodes()

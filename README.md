# When are rollouts worth it? AlphaGo's value-network / rollout mixing, reproduced on Connect Four

Deep Learning (NYU Tandon, Fall 2026), Project 3 — Rin Song (rs10634)

AlphaGo (Silver et al., 2016) evaluates leaves of its search tree with a mix of a value network and fast
rollouts, `V = (1-λ)·v_θ + λ·z`, and found λ = 0.5 best. This repository rebuilds every AlphaGo component
at Connect Four scale (6×7) and asks **how the best λ depends on the quality of the value network**.
Connect Four is solved, so every move of every agent is scored against perfect play.

The report is [`report.pdf`](report.pdf).

## What is in here
| Path | What it does |
|---|---|
| `c4/c4lib.c` | Bitboard Connect Four, perfect (weak) solver (negamax + alpha-beta + transposition table, after Pons), fast rollout policy. Compiled automatically on first import. |
| `c4/game.py` | Python game state + ctypes bindings. |
| `c4/test_engine.py` | Checks the solver against brute force and times it. |
| `c4/gen_positions.py` | Solver-labelled positions (the "expert data"). |
| `c4/make_testset.py` | Fresh held-out test set of decision positions (never in training data). |
| `c4/nets.py` | SL policy network and value network (4-layer CNNs, 112,725 / 114,882 parameters). |
| `c4/train.py` | `split`, `policy` (supervised on perfect moves), `selfplay` (value data, AlphaGo-style), `value`. |
| `c4/mcts.py` | AlphaGo-style PUCT search with leaf evaluation `(1-λ)·v + λ·z`. |
| `c4/experiments.py` | Perfect-move accuracy on the test set (with bootstrap CIs) and head-to-head matches. |
| `c4/analyze.py` | Builds every figure and `results/summary.json` from the saved results. |
| `configs/` | Exact experiment configurations. |
| `results/` | Raw results (per-position moves and correctness) and `summary.json`. |
| `models/` | Trained networks. |
| `logs/` | Training and experiment logs. |
| `notebook.ipynb` | Loads the results, shows the figures, and runs a small live demo. |

## Setup
```bash
pip install torch numpy matplotlib   # CPU is enough; gcc is needed for the C engine
```
Everything in the report was run on a 2-core CPU (no GPU). Rough times are given below.

## Reproduce
```bash
python -m c4.test_engine                                                     # solver check (~1 min)
python -m c4.gen_positions --out data/solver_positions.npz --minutes 28      # 70,873 labelled positions
python -m c4.train split
python -m c4.train policy --epochs 12                                        # ~2 min
python -m c4.train selfplay --games 63000 --out data/selfplay.npz            # ~3 min
python -m c4.train value --data data/selfplay.npz --n_games 2000  --seed 0 --out models/value_weak_s0.pt
python -m c4.train value --data data/selfplay.npz --n_games 10000 --seed 0 --out models/value_medium_s0.pt
python -m c4.train value --data data/selfplay.npz --n_games 60000 --seed 0 --out models/value_strong_s0.pt
python -m c4.train value --data data/selfplay.npz --n_games 2000  --seed 1 --out models/value_weak_s1.pt
python -m c4.train value --data data/selfplay.npz --n_games 60000 --seed 1 --out models/value_strong_s1.pt
python -m c4.make_testset 5                                                  # fresh test positions
python -m c4.experiments accuracy --name E1 --configs configs/e1.json        # components
python -m c4.experiments accuracy --name E2 --configs configs/e2.json        # λ sweep, seed 0
./run_rest.sh                                                                # seed 1, medium net, budgets, matches
python -m c4.analyze                                                         # figures + results/summary.json
```
Seeds: data generation workers 1000/1001 (training) and 1100/1101 (test); network seeds 0 and 1; rollout seeds
are derived from the experiment seed and worker id, so every run is deterministic on the same machine.

## Main result
See `results/summary.json` and the report. In short: mixing value network and rollouts beats either alone,
and the best λ moves towards rollouts when the value network is weak.

## Acknowledgements
The solver follows Pascal Pons' Connect Four solver tutorial (blog.gamesolver.org). With the instructor's
permission, I used an AI coding assistant (Claude, Anthropic) to help write and debug the code and to
help draft the report; I checked the code and every reported number against the saved results.

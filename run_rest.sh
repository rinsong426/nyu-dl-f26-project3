#!/bin/sh
# runs after value nets s1/medium exist
set -e
python3 -m c4.experiments accuracy --name E2s1 --configs configs/e2s1.json --seed 1
python3 -m c4.experiments accuracy --name E2med --configs configs/e2med.json
python3 -m c4.experiments accuracy --name E3 --configs configs/e3.json
S='{"type":"mcts","lam":0.5,"sims":100,"value":"models/value_strong_s0.pt"}'
python3 -m c4.experiments match --name matches --a "$S" --b '{"type":"mcts","lam":0.0,"sims":100,"value":"models/value_strong_s0.pt"}'
python3 -m c4.experiments match --name matches --a "$S" --b '{"type":"mcts","lam":1.0,"sims":100}'
W='{"type":"mcts","lam":0.5,"sims":100,"value":"models/value_weak_s0.pt"}'
python3 -m c4.experiments match --name matches --a "$W" --b '{"type":"mcts","lam":0.0,"sims":100,"value":"models/value_weak_s0.pt"}'
python3 -m c4.experiments match --name matches --a "$S" --b '{"type":"policy"}'
echo ALLDONE

"""Builds notebook.ipynb (results walkthrough + live demo). Executed with nbconvert so outputs are saved."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
C.append(nbf.v4.new_markdown_cell(
    "# AlphaGo's value-network / rollout mixing on Connect Four\n"
    "Deep Learning Project 3 — Rin Song. This notebook loads the saved results (`results/*.json`), "
    "shows the figures used in the report, and runs a small live demo of the search. "
    "All numbers here are read from files written by `c4/experiments.py`."))
C.append(nbf.v4.new_code_cell(
    "import json, numpy as np, torch\n"
    "from c4.nets import load, n_params\n"
    "from c4.game import from_moves, new_seed\n"
    "pol = load('models/policy.pt', 'policy'); val = load('models/value_strong_s0.pt', 'value')\n"
    "print('policy net params:', f'{n_params(pol):,}', '| value net params:', f'{n_params(val):,}')\n"
    "S = json.load(open('results/summary.json'))\n"
    "print('test set:', S['test_set'])"))
C.append(nbf.v4.new_markdown_cell("## Value-network quality on the test positions (MSE against the true game value)"))
C.append(nbf.v4.new_code_cell(
    "for k, v in sorted(S['value_quality'].items()):\n"
    "    print(f\"{k:10s} trained on {v['n_games']:6d} self-play games | MSE vs true value {v['mse_vs_true']:.3f}\")"))
C.append(nbf.v4.new_markdown_cell("## E1 — each component alone vs the full search"))
C.append(nbf.v4.new_code_cell(
    "for k, v in S['E1'].items():\n"
    "    print(f\"{k:40s} {v['acc']*100:5.1f}%  CI [{v['ci95'][0]*100:.1f}, {v['ci95'][1]*100:.1f}]  {v['ms']:.0f} ms/move\")"))
C.append(nbf.v4.new_code_cell("from IPython.display import IFrame, Image\nimport subprocess\n"
                              "for f in ['components', 'lambda', 'sims', 'phase']:\n"
                              "    subprocess.run(['pdftoppm', '-png', '-r', '110', '-singlefile', f'report/figs/{f}.pdf', f'report/figs/{f}'])\n"
                              "Image('report/figs/components.png')"))
C.append(nbf.v4.new_markdown_cell("## E2 — accuracy as a function of λ, for value networks of different quality"))
C.append(nbf.v4.new_code_cell(
    "for vn, pts in S['E2'].items():\n"
    "    print(vn, ' '.join(f'λ={p[0]}: {p[1]*100:.1f}%' for p in pts))\n"
    "Image('report/figs/lambda.png')"))
C.append(nbf.v4.new_markdown_cell("## E3 — simulation budget"))
C.append(nbf.v4.new_code_cell("Image('report/figs/sims.png')"))
C.append(nbf.v4.new_markdown_cell("## Failure analysis and head-to-head games"))
C.append(nbf.v4.new_code_cell("print(json.dumps(S['failure'], indent=1))\nprint(json.dumps(S['matches'], indent=1))\nImage('report/figs/phase.png')"))
C.append(nbf.v4.new_markdown_cell("## Live demo: the three evaluators on one position"))
C.append(nbf.v4.new_code_cell(
    "from c4.nets import Evaluator\nfrom c4.mcts import search, best_move\n"
    "from c4.experiments import load_test\nstates, vals, _ = load_test()\ns = states[0]\nprint(s.render())\n"
    "print('solver value of each column (+1 win / 0 draw / -1 loss, -9 full):', s.move_values())\n"
    "ev = Evaluator(pol, val)\n"
    "for lam in (0.0, 0.5, 1.0):\n"
    "    root = search(s, ev, lam=lam, sims=200, seed_ref=new_seed(1))\n"
    "    print(f'λ={lam}: plays column {best_move(root)}, visit counts {root.N.astype(int)}')"))
nb["cells"] = C
nbf.write(nb, "notebook.ipynb")

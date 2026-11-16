"""Regenerate Table 1 ("Network connection weights and thresholds") of Li, Li & Chen (2022),
Comput Intell Neurosci 2022:8395505, from MATLAB's legacy rand('state',0) stream, using NumPy only.

The stream: matlab_v5_rand_state0_draws.txt holds the first 5006 draws of
    rand('state', 0); x = rand(5006, 1)
(MATLAB's legacy "v5" generator; it is not MT19937, so NumPy/Octave cannot produce it and the
draws were exported from MATLAB R2026b; export_draws.m shows how to redo that).

Recipe (a 3-58-1 tansig/purelin network initialised the way MATLAB's newff does by default):
  * 4773 draws are consumed before the network is created (not explained, see README);
  * hidden layer, Nguyen-Widrow (initnw): rands(58,3) = -1 + 2*rand(58,3), filled column by
    column (draws 4773..4946); every row is scaled to length 1.4 * 58**(1/3); the threshold of
    hidden node i is sign(w_i1) * length * linspace(-1, 1, 58)[i];
  * output layer, rands: 58 weights (draws 4947..5004) and the output threshold (draw 5005).

Writes compare.csv; exits non-zero unless every claimed cell equals the printed value rounded
to its printed precision (4 decimals). The printed output weight and threshold of hidden nodes
16-20 are not claimed: they are reported separately (see README, "Not explained").
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TABLE = next(HERE.glob("Comput-Intell-Neurosci-*.csv"))
S, R, P0 = 58, 3, 4773          # hidden nodes, inputs, draws consumed before newff
NOT_CLAIMED = set(range(16, 21))   # nodes whose printed output weight / threshold are copies of nodes 11-15

draws = np.loadtxt(HERE / "matlab_v5_rand_state0_draws.txt")
assert draws.shape == (5006,)
r = -1 + 2 * draws                                    # rands

# hidden layer: Nguyen-Widrow
w_raw = r[P0:P0 + S * R].reshape(R, S).T              # rand(58,3) fills column by column
length = 0.7 * S ** (1.0 / R) * 2.0                   # = 5.4192...
W = w_raw / np.linalg.norm(w_raw, axis=1, keepdims=True) * length
B = np.sign(w_raw[:, 0]) * length * np.linspace(-1, 1, S)
# output layer: rands
Wo = r[P0 + S * R:P0 + S * R + S]
bo = r[P0 + S * R + S]
assert P0 + S * R + S == 5005

rows = list(csv.DictReader(open(TABLE, encoding="utf-8")))
cols = ["Input node i=1", "Input node i=2", "Input node i=3", "Output node j", "Threshold b"]


def gen_for(i, col):
    if i == S:                                         # the 'Output node 1' cell
        return float(bo) if col == "Threshold b" else None
    k = cols.index(col)
    return float(W[i, k]) if k < 3 else float(Wo[i]) if k == 3 else float(B[i])


out, n_claim, n_ok, n_unc, n_unc_ok = [], 0, 0, 0, 0
head = ["Hidden layer node j"]
for c in cols:
    head += [f"{c}_published", f"{c}_generated", f"{c}_diff"]
for i, row in enumerate(rows):
    line = [row["Hidden layer node j"]]
    node = i + 1
    for c in cols:
        txt = row[c].strip()
        g = gen_for(i, c)
        if txt == "" or g is None:
            line += ["", "", ""]
            continue
        pub = float(txt)
        ok = round(g, 4) == pub                        # printed with 4 decimals (trailing zeros dropped)
        d = pub - g
        line += [txt, repr(g), "0" if d == 0 else f"{d:.2e}"]
        if node in NOT_CLAIMED and c in ("Output node j", "Threshold b") and i < S:
            n_unc += 1
            n_unc_ok += ok
        else:
            n_claim += 1
            n_ok += ok
            if not ok:
                print("MISMATCH", row["Hidden layer node j"], c, txt, g)
    out.append(line)

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(head)
    w.writerows(out)

print(f"not claimed (nodes 16-20, printed output weight and threshold): {n_unc_ok} of {n_unc} reproduced")
print(f"{n_ok} of {n_claim} claimed cells reproduced (input weights, output weights, thresholds, output threshold)")
sys.exit(0 if n_ok == n_claim else 1)

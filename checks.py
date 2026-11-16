"""Consistency checks on Table 1 that need no generator (1-4), plus how unique the stream
position is (5) and what the paper says about its sample sizes (6)."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(next(HERE.glob("Comput-Intell-Neurosci-*.csv")), encoding="utf-8")))
S = 58
hid = rows[:S]
W = np.array([[float(r[f"Input node i={k}"]) for k in (1, 2, 3)] for r in hid])
Wo = np.array([float(r["Output node j"]) for r in hid])
B = np.array([float(r["Threshold b"]) for r in hid])
L = 0.7 * S ** (1 / 3) * 2
lin = np.linspace(-1, 1, S)
odd = np.arange(15, 20)                      # 0-based indices of hidden nodes 16-20

print("1. length of each node's printed input-weight vector (3 weights), nodes 1-58")
n = np.linalg.norm(W, axis=1)
print(f"   min {n.min():.4f}, max {n.max():.4f}; target 1.4*58^(1/3) = {L:.4f}; "
      f"{int((abs(n - L) < 2e-4).sum())} of {S} within 2e-4 (printing 4 decimals allows ~1e-4)")

print("2. thresholds follow a fixed ladder: b_i = sign(w_i1) * L * linspace(-1,1,58)[i], from printed values")
pred = np.sign(W[:, 0]) * L * lin
ok = np.abs(pred - B) < 2e-4
print(f"   {int(ok.sum())} of {S} printed thresholds equal the ladder value to 2e-4 (using the printed w_i1 sign);"
      f" misses: nodes {[int(i) + 1 for i in np.where(~ok)[0]]}")
keep = np.setdiff1d(np.arange(S), odd)
sg = np.sign(B) == np.sign(W[:, 0]) * np.sign(lin)
print(f"   sign(b_i) == sign(w_i1) * sign(linspace_i): {int(sg[keep].sum())} of {len(keep)} nodes outside 16-20, "
      f"{int(sg[odd].sum())} of 5 within 16-20")

print("3. printed output weight and threshold of hidden nodes 16-20 vs nodes 11-15")
for name, v in (("Output node j", Wo), ("Threshold b", B)):
    same = np.array_equal(v[15:20], v[10:15])
    print(f"   {name}: nodes 16-20 == nodes 11-15 as printed: {same}; "
          f"values {v[10:15].tolist()}")
print("   input weights of nodes 16-20 vs 11-15 equal: "
      f"{[bool(np.array_equal(W[15 + k], W[10 + k])) for k in range(5)]}")

draws = np.loadtxt(HERE / "matlab_v5_rand_state0_draws.txt")
r = -1 + 2 * draws
print("4. the same nodes against the stream (rands at draws 4957-4966 = output weights of nodes 11-20)")
gen = r[4947 + 10:4947 + 20]
print("   stream  :", [round(float(x), 4) for x in gen])
print("   printed :", Wo[10:20].tolist())
print(f"   nodes 11-15 equal: {all(round(float(g), 4) == p for g, p in zip(gen[:5], Wo[10:15]))};"
      f" nodes 16-20 equal: {any(round(float(g), 4) == p for g, p in zip(gen[5:], Wo[15:20]))}")

print("5. how unique is stream position 4773 for the first node's input-weight direction?")
d = W[0] / np.linalg.norm(W[0])
hits = []
for p in range(0, 5006 - 3 * S):
    v = np.array([r[p], r[p + S], r[p + 2 * S]])
    if np.abs(v / np.linalg.norm(v) - d).max() < 2e-5:
        hits.append(p)
print(f"   start positions (0-{5006 - 3 * S - 1}) where rands(58,3) gives node 1's printed direction to 2e-5: {hits}")
alt = [p for p in range(0, 5006 - 3) if np.abs(r[p:p + 3] / np.linalg.norm(r[p:p + 3]) - d).max() < 2e-5]
print(f"   same test for a row-major (node-by-node) fill: {alt}")

print("6. sample sizes the paper gives for the training set")
print("   Section 4.1 step (2): 'Xi, Oi i=1..160', 'n = 1, 2,...,160'; Section 5.1: '198 groups ... 159 groups were used for training,"
      " and 39 groups ... verification'; 159 + 39 =", 159 + 39)

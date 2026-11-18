# Reproducing data in "Prediction Model of Stress Intensity Factor of Circumferential Through Crack in Elbow Based on Neural Network" with a random number generator

**Summary**

- All 281 claimed cells of Table 1 ("Network connection weights and thresholds") are reproduced at the printed four decimals: the 174 input weights, 53 output weights, 53 hidden thresholds and the output-node threshold.
- Recipe: MATLAB's legacy generator, `rand('state',0)`, draws 4773-5005, used as the default initialisation of a 3-58-1 network (Nguyen-Widrow for the hidden layer, uniform on [-1, 1) for the output layer).
- The paper says Table 1 was "obtained" by training the network (Section 5.2.1) and does not say the table shows initial weights. The printed values are reproduced by an untrained initialisation: all 58 input-weight vectors have the same length (5.4192) and the thresholds lie on a fixed ladder.
- Ten cells do not reproduce: the printed output weights and thresholds of hidden nodes 16-20 are copies of those of nodes 11-15.

## Paper

Xiaohong Li, Xianghui Li, Bin Chen. "Prediction Model of Stress Intensity Factor of Circumferential Through Crack in Elbow Based on Neural Network". *Computational Intelligence and Neuroscience*, 2022, article 8395505. DOI: [10.1155/2022/8395505](https://doi.org/10.1155/2022/8395505). Europe PMC: [PMC8956422](https://europepmc.org/article/MED/35341194).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Table

Table 1, "Network connection weights and thresholds", is printed in six blocks (hidden nodes 1-10, 11-20, 21-30, 31-40, 41-50, 51-58). Each block lists, for every hidden node, three input weights (rows "Input node i"), one "Output node j" weight and one "Threshold b". The last block also has one value, -0.1685, in a column headed "Output node 1". It is the next draw in the stream after the output weights, so we read it as the output node's threshold. The paper does not label it.

What the paper says about the network (quoted):

- Section 4.1: "(1)Initialization: set all synaptic weights and thresholds to the minimum random number."
- Section 4.2: "The network topology is QG3—58—1, as shown in Figure 6. The “tansig” function is used as the activation function, the “purelin” function is used as the activation function in the output layer, and the “trainlm” algorithm is used for training."
- Section 5.2.1: "...the training samples are quantified to the range of [−1, 1], and the error variation diagram of the network training process shown in Figure 7, as well as the connection weights of each layer and the threshold of each neuron of the network model shown in Table 1, is obtained. Through comprehensive analysis of Figure 7 and Table 1, it can be seen that the network training of this method reaches very high accuracy in step 4500..."
- Data Availability: "The raw data supporting the conclusions of this article will be made available by the authors, without undue reservation."

The paper does not name MATLAB, and says nothing about how the weights in Table 1 were produced or whether they are initial or trained values.

## Finding

`replay.py` regenerates Table 1 from the first 5,006 draws of the legacy MATLAB generator seeded with 0. The probable original code is:

```matlab
rand('state', 0);                         % legacy generator (also MATLAB's start-up state up to R2006b)
rand(4773, 1);                            % draws 0-4772 are used before the network is created (not identified)

S = 58;  R = 3;                           % 3 inputs, 58 hidden nodes, 1 output node
len = 0.7 * S^(1/R) * 2;                  % Nguyen-Widrow length of each input-weight vector, 5.4192

% hidden layer (draws 4773-4946), the default initialisation of newff (Nguyen-Widrow)
w = -1 + 2 * rand(S, R);                  % rands(58,3), filled column by column
IW = w ./ repmat(sqrt(sum(w.^2, 2)), 1, R) * len;   % Table 1 "Input node i=1", "i=2", "i=3" (row j = hidden node j)
b1 = sign(w(:, 1)) .* len .* linspace(-1, 1, S)';   % Table 1 "Threshold b" (hidden nodes)

% output layer (draws 4947-5005), the default initialisation of newff (rands)
LW = -1 + 2 * rand(1, S);                 % Table 1 "Output node j" (draws 4947-5004)
b2 = -1 + 2 * rand;                       % Table 1 "Output node 1" threshold (draw 5005)

disp(round(IW * 1e4) / 1e4);              % Table 1, three input-weight columns
disp(round(LW' * 1e4) / 1e4);             % Table 1, output weight column
disp(round(b1 * 1e4) / 1e4);              % Table 1, threshold column
disp(round(b2 * 1e4) / 1e4);              % Table 1, output-node threshold
```

(`newff` was not run here: no MATLAB on this machine. `replay.py` implements the initialisation in NumPy.)

- **Output layer (draws 4947-5005).** The output weights are `-1 + 2*rand`, one per hidden node (4947-5004), and the output threshold is the next draw (5005). The screen found 49 of these values; nodes 11-15 (draws 4957-4961) add 5 more, 54 in all.
- **Hidden layer (draws 4773-4946).** `rand(58,3)` is filled column by column, so column k holds the weights from input k to all 58 nodes. Each row is rescaled to length 1.4 x 58^(1/3) = 5.4192, which gives the 174 input weights. The threshold of node i is `sign(w_i1) * 5.4192 * linspace(-1,1,58)[i]`, which uses only the sign of the stream draw.
- This is the unrounded stream; the printed values are the generated values rounded to four decimals.
- Position 4773 is the only start position in draws 0-4831 where the stream gives node 1's printed direction (`checks.py`, item 5).
- The paper does not say these values were generated randomly.

Run `python replay.py`. It prints:

```
not claimed (nodes 16-20, printed output weight and threshold): 0 of 10 reproduced
281 of 281 claimed cells reproduced (input weights, output weights, thresholds, output threshold)
```

## Published vs generated values

Selected rows (first, last, and the nodes around the mismatch); all 59 rows with exact values are in `compare.csv`. Generated values are rounded to four decimals.

<table>
<tr><th rowspan="2">Hidden layer node j</th><th colspan="2">Input node i=1</th><th colspan="2">Input node i=2</th><th colspan="2">Input node i=3</th><th colspan="2">Output node j</th><th colspan="2">Threshold b</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>4.3785</td><td>4.3785</td><td>1.2491</td><td>1.2491</td><td>-2.9388</td><td>-2.9388</td><td>0.4383</td><td>0.4383</td><td>-5.4192</td><td>-5.4192</td></tr>
<tr><td>2</td><td>-3.1792</td><td>-3.1792</td><td>-3.3175</td><td>-3.3175</td><td>-2.8731</td><td>-2.8731</td><td>0.5581</td><td>0.5581</td><td>5.2291</td><td>5.2291</td></tr>
<tr><td>3</td><td>2.4674</td><td>2.4674</td><td>2.8006</td><td>2.8006</td><td>3.929</td><td>3.9290</td><td>-0.6342</td><td>-0.6342</td><td>-5.0389</td><td>-5.0389</td></tr>
<tr><td>14</td><td>3.7164</td><td>3.7164</td><td>2.7578</td><td>2.7578</td><td>2.8197</td><td>2.8197</td><td>-0.0452</td><td>-0.0452</td><td>-2.9473</td><td>-2.9473</td></tr>
<tr><td>15</td><td>2.6689</td><td>2.6689</td><td>3.2876</td><td>3.2876</td><td>3.3818</td><td>3.3818</td><td>-0.2266</td><td>-0.2266</td><td>-2.7572</td><td>-2.7572</td></tr>
<tr><td>16</td><td>3.09</td><td>3.0900</td><td>-1.8204</td><td>-1.8204</td><td>-4.0628</td><td>-4.0628</td><td>0.9053</td><td>-0.5132</td><td>3.5177</td><td>-2.5670</td></tr>
<tr><td>17</td><td>-2.321</td><td>-2.3210</td><td>4.7142</td><td>4.7142</td><td>1.3257</td><td>1.3257</td><td>0.7169</td><td>0.1986</td><td>3.3276</td><td>2.3769</td></tr>
<tr><td>20</td><td>5.1046</td><td>5.1046</td><td>-1.1519</td><td>-1.1519</td><td>1.4087</td><td>1.4087</td><td>-0.2266</td><td>0.3075</td><td>-2.7572</td><td>-1.8064</td></tr>
<tr><td>21</td><td>-3.4534</td><td>-3.4534</td><td>2.4541</td><td>2.4541</td><td>-3.3792</td><td>-3.3792</td><td>0.4937</td><td>0.4937</td><td>1.6163</td><td>1.6163</td></tr>
<tr><td>57</td><td>-1.3532</td><td>-1.3532</td><td>-4.034</td><td>-4.0340</td><td>-3.3562</td><td>-3.3562</td><td>0.4252</td><td>0.4252</td><td>-5.2291</td><td>-5.2291</td></tr>
<tr><td>58</td><td>-4.0905</td><td>-4.0905</td><td>-1.7712</td><td>-1.7712</td><td>-3.0819</td><td>-3.0819</td><td>-0.3411</td><td>-0.3411</td><td>-5.4192</td><td>-5.4192</td></tr>
<tr><td>Output node 1</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>-0.1685</td><td>-0.1685</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. The 58 printed input-weight vectors all have length 5.4192-5.4193 (target 1.4 x 58^(1/3) = 5.4192): 58 of 58 within 2e-4.
2. From the printed values alone, 53 of 58 thresholds equal `sign(w_i1) * 5.4192 * linspace(-1,1,58)[i]` to 2e-4; the misses are nodes 16-20. The sign relation holds for 53 of 53 other nodes.
3. For nodes 16-20 the printed "Output node j" values (0.9053, 0.7169, 0.644, -0.0452, -0.2266) and "Threshold b" values equal those of nodes 11-15, while their input weights differ from nodes 11-15 and do reproduce.
4. The stream gives -0.5132, 0.1986, 0.6813, 0.321, 0.3075 as output weights for nodes 16-20. None is printed.
5. Stream position 4773 is unique in draws 0-4831 for node 1's input-weight direction.
6. Sample sizes: Section 5.1 gives 198 samples (159 training + 39 verification); Section 4.1 step (2) says 160 training samples.

## Not explained

- **Hidden nodes 16-20: 10 cells.** The printed output weights and thresholds are copies of nodes 11-15 and do not match the stream (0 of 10). Possible explanations: a copy-and-paste slip when the table was typeset, or values from another source. Not established.
- **The first 4773 draws.** The stream is consumed before the network is created. We could not identify what used them (earlier networks, data preparation or other calls).
- **Whether the table shows initial or trained weights.** The paper reports training to step 4500; the table equals the initialisation. We have no access to the authors' network.
- **The -0.1685 cell** is not labelled in the paper (see Table, above).

## Open checks

- Re-export the draws in MATLAB (`export_draws.m`, not run here) and confirm the file.
- Run `newff` with this architecture after consuming 4773 draws in MATLAB and compare `net.IW{1}`, `net.b{1}`, `net.LW{2,1}` and `net.b{2}` with `compare.csv`.
- Ask whether Table 1 was exported before or after training: weights after `trainlm` training would normally differ from the initial ones.
- The training data and Figure 7 are not available; the reported errors (mean square deviation 2.7902 x 10^-7, 0.19% relative error) cannot be recomputed.
- No earlier version of this work (thesis, preprint, conference paper) was searched for.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, 2026-11-14).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | Table 1, row 'Output node j' | `matlab_v5:uniform`, seed 0, value = `-1 + 2 * draw` | — | 4947–4956 | 10 of 10 |
| F1B2 | Table 1, row 'Output node j' | `matlab_v5:uniform`, seed 0, value = `-1 + 2 * draw` | — | 4967–4976 | 10 of 10 |
| F1B3 | Table 1, row 'Output node j' | `matlab_v5:uniform`, seed 0, value = `-1 + 2 * draw` | — | 4977–4986 | 10 of 10 |
| F1B4 | Table 1, row 'Output node j' | `matlab_v5:uniform`, seed 0, value = `-1 + 2 * draw` | — | 4987–4996 | 10 of 10 |
| F1B5 | Table 1, row 'Output node j' | `matlab_v5:uniform`, seed 0, value = `-1 + 2 * draw` | — | 4997–5005 | 9 of 9 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `Comput-Intell-Neurosci-2022-PMC8956422-10.1155--2022--8395505-elbow-crack-network-weights.csv` | Table 1 transcribed, one row per hidden node (ASCII minus signs) |
| `replay.py` | regenerates all cells with NumPy; writes `compare.csv`; exits non-zero on a mismatch |
| `matlab_v5_rand_state0_draws.txt` | first 5,006 draws of MATLAB `rand('state',0)`, exported from MATLAB R2026b |
| `export_draws.m` | MATLAB code that writes that file (not run here) |
| `compare.csv` | published, generated (exact) and difference for every cell |
| `checks.py` | checks that need no generator |
| `requirements.txt` | `numpy` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated.** None in the article.

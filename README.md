# qec-decode-bench

Monte Carlo benchmark of surface-code memory decoding. It compares minimum-weight perfect matching (PyMatching) with a greedy matcher on the same syndromes, across code distance and physical error rate, and records logical error per round and decode time.

## Reproduce

Python 3.11 or newer.

```sh
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[test]"
pytest
qec-bench run
```

The default run is d = 3, 5, 7, seven error rates from 0.2% to 1.5%, 10,000 shots per point and seed 2026. It took about 17 s on a single x86_64 core and overwrites `results/`.

Other sweeps:

```sh
qec-bench run --shots 200000 --error-rates 0.001 0.002 0.003 --out results/low-p
qec-bench run --noise phenomenological --error-rates 0.01 0.02 0.03 0.04 --out results/pheno
qec-bench run --rounds 25 --out results/long-memory
```

Failure counts repeat exactly for the same seed, Stim version and SIMD width. Stim does not guarantee identical samples across versions or architectures. Timings vary from run to run. `results/results.json` records the versions used.

## Results

Circuit-level noise, rounds = d. A selection from [`results/results.md`](results/results.md), which also has failure counts and 95% intervals.

| d | p | MWPM error/round | greedy error/round | MWPM µs/shot | greedy µs/shot |
|--:|--:|--:|--:|--:|--:|
| 3 | 0.2% | 8.0e-04 | 9.0e-04 | 0.12 | 9 |
| 3 | 0.6% | 8.1e-03 | 9.9e-03 | 0.34 | 18 |
| 3 | 1.5% | 4.5e-02 | 4.8e-02 | 0.94 | 26 |
| 5 | 0.2% | 2.2e-04 | 2.0e-03 | 1 | 23 |
| 5 | 0.6% | 4.7e-03 | 1.9e-02 | 3.6 | 34 |
| 5 | 1.5% | 4.5e-02 | 8.5e-02 | 9.8 | 58 |
| 7 | 0.2% | 4.3e-05 | 7.9e-04 | 3.1 | 36 |
| 7 | 0.6% | 2.4e-03 | 1.3e-02 | 12 | 81 |
| 7 | 1.5% | 5.3e-02 | 9.7e-02 | 42 | 334 |

![Logical error rate per round against physical error rate](results/logical_error.png)

- With matching, d = 7 beats d = 5 beats d = 3 up to p = 0.8%. The curves meet near 1.1% and the order is reversed at 1.5%.
- Greedy has no common crossing point in this range. d = 5 is worse than d = 3 at every sampled rate, and d = 7 is only better than d = 3 at the low end, by less than the statistical uncertainty at 0.2%.
- Both decoders correct every single circuit fault (tested at d = 3 and 5). Matching also corrects all sampled two-fault combinations at d = 5; greedy does not. Extra distance therefore gives greedy more ways to fail without reliably raising the number of faults it can tolerate.
- Greedy is not faster here. At d = 7 and p = 1.5% it takes 334 µs per shot against 42 µs for PyMatching.

## Method

`circuits.py` uses Stim's generated `surface_code:rotated_memory_z` circuit. With `--noise circuit`, p sets the depolarization after Clifford gates, data depolarization before each round, and measurement and reset flip probabilities. `phenomenological` keeps only the data and measurement terms.

Both decoders use the matching graph built from the detector error model, with log-likelihood edge weights.

The greedy decoder precomputes shortest paths between all detectors and to the boundary. Per shot it takes the cheapest available match, ranked by path weight per defect removed, so a boundary match competes at twice its weight. Ranking by raw weight is the obvious first version, but it miscorrects some single faults next to the boundary.

Per-shot failure probability P over r rounds is converted to a per-round rate with `(1 - (1 - 2P)**(1/r)) / 2`.

## Limitations

- The noise is uniform and Pauli-only: no leakage, crosstalk, biased or drifting rates, and no separate idle noise during gates and measurement. The phenomenological option is simpler still and its thresholds are not comparable with the circuit-level ones.
- Only Z memory is simulated.
- With rounds = d, initialization and final readout are a noticeable fraction of each experiment, so the per-round rates and crossing points are finite-size estimates, not an asymptotic threshold.
- 10,000 shots is small. At d = 7 and p = 0.2% matching sees only a handful of failures. Use far more shots before quoting low-p numbers.
- `decompose_errors=True` drops correlations between X and Z detection events. Correlated or belief-matching decoders can do better.
- Decode times are batch averages on a CPU, excluding graph construction. PyMatching is compiled; the greedy loop is Python, so the timing compares these implementations and says little about the two algorithms.
- A superconducting surface-code cycle is about 1 µs. At d = 7 and p = 1.5%, PyMatching averages 6.0 µs per round here and greedy 48 µs. Real-time decoding also depends on streaming, tail latency and data transfer, none of which are measured.

## Layout

```
src/qec_decode_bench/
  circuits.py    memory circuits
  decoders.py    matching wrapper and greedy baseline
  benchmark.py   seeded sweeps, intervals, timing
  report.py      JSON, Markdown and plots
  cli.py         qec-bench
tests/test_decoder.py
results/         output of the default run
```

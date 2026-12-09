# Code for "Unpleasant Arithmetic as a War of Attrition"

All commands are run from this folder. Each program writes its printed output to the screen; the file named in
the table is that output saved, or the file the program writes itself.

Statements are numbered as in the PDF. Comment lines and printed lines of some programs use older names:
"Proposition N'" (`cexM.py`) is Proposition 5; "C1 (TFa)" (`cexM.py`) and "Theorem C1(delta>0)" (`thm_delta.py`)
are Theorem 6; "Lemma (i)" (`tm_lemma_i.py`, `tm_lemma_i_bnb.py` and its output) is Lemma 4; "Prop X"
(`tm9_face.py`) is Proposition 7; the other names are explained in Appendix H of the paper.

## Requirements

- Python 3.11 (the outputs here were produced with Python 3.11.0).
- NumPy 2.0 or later is required, because several programs use `np.trapezoid`, which was added in NumPy 2.0
  (`tm0_identity.py`, `tm6_checks.py`, `tm8_reduction.py`, `tm8_fd.py`, `tm9_face.py`, `tm10_box.py`, `tm_hunt.py`,
  among others). Versions used: NumPy 2.4.2.
- SciPy (used: 1.17.1), SymPy (used: 1.14.0; only `tm7_closedforms.py`), mpmath (used: 1.3.0).
- Standard library only otherwise (multiprocessing, json, random, itertools, collections, fractions, sys, time,
  warnings).

Run times are wall times on the machine used for the outputs (Windows 11, Intel i7-10875H, 8 cores, shared with
other jobs). Programs that open a `multiprocessing.Pool` use the number of workers given in the table; on a machine
with fewer free cores they take longer.

## Programs

### Equilibrium solver and the numerical sections

| Program | Statement it supports | Command | Output | Run time |
|---|---|---|---|---|
| `model3.py` | Equilibrium solver of Theorem 1 (imported by most programs below); its own run is a self-test | `python model3.py` | `model3.out` | 24 s |
| `scan_signs3.py` | Table 2 (1,498 draws; no exception to the backfire sign in the 673 TM and TFa draws; helpful tightening fails in a third of the general TF draws) | `python scan_signs3.py` | `scan_signs3.out` | 22 min |
| `scan_robust2.py` | Table 3 (minimizer of expected inflation, regime switch, equation (2)) and the quasi-convexity sentence before it | `python scan_robust2.py` | `scan_robust2.out` | 2 h 9 min |
| `cex.py` | Proposition 3 (dEPi/dr = -0.967, dP_M/dr = -0.379) and the path in delta after it | `python cex.py` | `cex.out` | 27 s |
| `cexQ2.py` | The treasury's condition (Q2) cannot be dropped from Theorem 6 (Proposition 4 and the paragraph after it): examples in TFa and in TM inside the debt ranges, and the same examples with (Q2) restored | `python cexQ2.py` | `cexQ2.out` | 42 s |
| `cex_smalldelta.py` | Paragraph after Proposition 4: no bound on delta alone restores the sign when c_F = 0 (TM, rbar = g, d = 0, delta from 1e-5 to 1e-2) | `python cex_smalldelta.py` | `cex_smalldelta.out` | 23 s |
| `cexM.py` | Proposition 5 (the example and its two derivatives, with an adaptive-quadrature cross-check of the solver) | `python cexM.py` | `cexM.out`, `cexM.json` | 11 s |
| `mechM.py` | The expansion after Proposition 5: C = -111.7 and the predicted derivative against the solver as z_F tends to 1 | `python mechM.py` | `mechM.out` | 61 s |
| `dboundary.py` | After Proposition 3: "in a search over 234 draws, 66 flipped sign", and the reversals in TM | `python dboundary.py 400` (Pool of 8 workers) | `dboundary.out`, `dboundary.json` | 76 min with 3 workers |
| `truecond.py` | Section 5.1: (R rho) is sufficient, not necessary; the sign held in all 3,000 random draws without it | `python truecond.py` | `truecond.out` | 29 s |
| `boundchain.py` | Check of the bounds used in the proof of Theorem 3 in TFa (Y above its lower bound, Z below its upper bound) | `python boundchain.py` | `boundchain.out` | 34 s |
| `thm_delta.py` | Check of the bounds and signs of Theorem 6 on random draws that satisfy its hypotheses | `python thm_delta.py 300` (Pool of 4 workers) | `thm_delta.out` | 11 min with 1 worker |

### Section 7 (where the backfire stops)

| Program | Statement it supports | Command | Output | Run time |
|---|---|---|---|---|
| `tm5_lim.py` | Table 1 (theta_P and theta_E of the limit family, including S = 0.46), theta_E(0.9) = 11.70, and the minimum of theta_E (9.6631574286 at S = 0.460788) | `python tm5_lim.py` | `tm5_lim.out` | 18 s |
| `tm5_thr.py` | Sign functionals J_P and J_E for general parameters at delta = 0 (imported by `tm5_cmp.py`, `tm5_solvercheck.py`, `tm5_cmp_summary.py`); its own run prints thresholds against k | `python tm5_thr.py` | `tm5_thr.out` | 13 s |
| `tm5_cmp.py` | Evidence for Conjecture 1 (6,000 random draws) | `python tm5_cmp.py 1 1500`, `python tm5_cmp.py 2 1500`, `python tm5_cmp.py 3 1500`, `python tm5_cmp.py 4 1500` | `tm5_cmp_1.json` to `tm5_cmp_4.json` | not timed here |
| `tm5_cmp_summary.py` | The counts of the paragraph after Conjecture 1 read from `tm5_cmp_1.json` to `tm5_cmp_4.json` (6,000 draws, mu > 0 in a third, 2,877 reversals, smallest ratios), with a refinement of the smallest ratios | `python tm5_cmp_summary.py` | `tm5_cmp_summary.out` | 50 s |
| `tm5_delta.py` | "With delta > 0 under every hypothesis of Theorem 6, 235 draws ... all have the backfire sign" | `python tm5_delta.py 400` (Pool of 4 workers) | `tm5_delta.json` | 175 s with 3 workers |
| `tm5_solvercheck.py` | Section 8, "Thresholds with the full solver" (6.0e-5, -5.9e-5, 5.1e-5, -4.9e-5; 4.546 and 9.750 against 4.498 and 9.663) | `python tm5_solvercheck.py` | `tm5_solvercheck.out` | 42 s |
| `tm6_checks.py` | Numerical checks behind Lemma 3 and Theorem 9 | `python tm6_checks.py` | `tm6_checks.out` | 218 s |
| `tm7_closedforms.py` | Closed forms of J_P^0 and J_E^0, J_E^0(9.66; 0.46) = 8.6278758e-5, and the numerator used by `tm7_certE.py` | `python tm7_closedforms.py` | `tm7_closedforms.out` | 58 s |
| `tm7_cert4.py` | Theorem 10 (N_0 to N_3 = 0, N_4 = 81/8, N_5 to N_12, the bounds for n >= 13) | `python tm7_cert4.py` | `tm7_cert4.out` | 12 s |
| `tm8_reduction.py` | Checks of the covariance formulas of Theorem 11, part 2, and of Lemma 5 | `python tm8_reduction.py` | `tm8_reduction.out` | 346 s |
| `tm8_fd.py` | Finite-difference checks of the c-step and k-step formulas (imports `tm8_reduction.py`) | `python tm8_fd.py` | `tm8_fd.out` | 84 s |
| `tm_hunt.py` | Search at delta = 0 for TM points with a negative P_M derivative; writes `tm_hunt.json`, read by `tm0_cex.py` | `python tm_hunt.py` | `tm_hunt.json` | not timed here |
| `tm0_cex.py` | TM counterexamples at delta = 0 to the P_M sign (illustration of Proposition 6 and Theorem 8 (c)) | `python tm0_cex.py` | `tm0_cex.out` | 51 s |
| `tm0_identity.py` | Check of the TM identity in the proofs for Section 7 (Appendix D) | `python tm0_identity.py` | `tm0_identity.out` | 55 s |

### Certificates (Table 4, Lemma 4, Theorem 12)

The certificate logs (`*_log.txt`) are the saved printed output of the runs listed in Table 4, one run per log;
`tm9_face_log.txt` holds its three runs one after the other. Two log names differ from the program names:
`tm11_box_log.txt` is the saved output of `tm10_run.py` for S in [0.5, 0.9], and `tm12_tail_log.txt` is the
saved output of `tm12_tail2.py`. `tm9_face.py` and `tm10_box.py` are also imported as modules by the other certificate programs.

For the rows with a log (`*_log.txt`), the run time is the wall time of the run saved in the log. `tm9_face.py`,
`tm10_run.py`, `tm12_tail2.py`, `tm13.py` and `tm14.py` open a Pool of 4 workers; up to two of these programs were
running at the same time, on a machine shared with other jobs, so on a free machine they take less time.

| Program | Statement it supports | Command | Output | Run time |
|---|---|---|---|---|
| `tm7_certE.py` | Theorem 11: the bracket for Theta_E (row "limit family" of Table 4) | `python tm7_certE.py` | `tm7_certE.out` | 12 s |
| `tm9_face.py` | Table 4, row "face c = e = 0, k = 1" | `python tm9_face.py`, then `python tm9_face.py 0.9999 0.99 200`, then `python tm9_face.py 0.99999999 0.9999 200` | `tm9_face_log.txt` (the output of the three runs, one after the other) | 39 min (the three runs together) |
| `tm10_run.py` (with `tm10_box.py`) | Table 4, covariance rows, S in [0, 0.5] | `python tm10_run.py '{"S":[0,0.5,10],"c":[0,0.5,5],"e":[0,0.5,5],"k":[1,1.5,5]}'` | `tm10_box_log.txt` | 3 h 11 min |
| `tm10_run.py` (with `tm10_box.py`) | Table 4, covariance rows, S in [0.5, 0.9] | `python tm10_run.py '{"S":[0.5,0.9,8],"c":[0,0.5,5],"e":[0,0.5,5],"k":[1,1.5,5]}'` | `tm11_box_log.txt` | 7 h 37 min |
| `tm12_half.py` | Table 4, row "S <= 0.9, e >= 10 or c >= 5" (half-max) | `python tm12_half.py 0.9 5 10` | `tm12_half_log.txt` | 8 s |
| `tm12_tail2.py` | Table 4, row "S <= 0.9, rest" (Lemma 9) | `python tm12_tail2.py 0.9` | `tm12_tail_log.txt` | 3 h 31 min |
| `tm13.py` | Table 4, row "S in [0.9, 0.99]" | `python tm13.py 0.9 0.99 50 10` | `tm13_log.txt` | 3 h 11 min |
| `tm14.py` | Table 4, row "S in [0.98995, 1 - 5e-5]" (the upper end 0.01005 of 1 - S makes the slabs overlap those of `tm13.py`) | `python tm14.py 5e-5 0.01005 1.25` | `tm14_log.txt` | 10 h 1 min |
| `tm14a.py` | Theorem 12, called Theorem 14a in the program (the numbers of its proof) | `python tm14a.py` | `tm14a.out` | 5 s |
| `tm_lemma_i.py` | Lemma 4: grid supremum 0.845 = 2(sqrt 3 - 1)/sqrt 3 | `python tm_lemma_i.py` | `tm_lemma_i.out` | 68 s |
| `tm_lemma_i_bnb.py` | Lemma 4: branch and bound in floating point (36 terminal boxes, all below 1 - 1e-3) | `python tm_lemma_i_bnb.py` | `tm_lemma_i_bnb.out` | 9 s |
| `ulp_test.py` | Test of the accuracy of NumPy's `log` and `exp` assumed by the float64 certificates | `python ulp_test.py` | `ulp_test.out` | 53 s |

## Modules imported by other programs, and supporting files

- `rdag2.py`: equation (2), the last column of Table 3; imported by `scan_robust2.py`.
- `noM.py`: the function `pplus` (the conditions (P+)); imported by `cexM.py`, `cexQ2.py` and `noM2_check.py`.
- `noM2_check.py`: the function `params` that rebuilds the example of Proposition 5; imported by `cexM.py`, and
  through it by `mechM.py`.
- `tm_hunt.py` with `tm_hunt.json`: `tm_hunt.py` writes `tm_hunt.json`, which `tm0_cex.py` reads. Running
  `tm_hunt.py` again overwrites `tm_hunt.json`.
- `dboundary.py` and `truecond.py`: stand-alone programs (not imported by others) whose outputs give the numbers
  quoted after Proposition 3 and in Section 5.1; see the first table.
- `cexQ2.py`: besides its own output, provides the hypothesis test `hyps` used by `cex_smalldelta.py`.

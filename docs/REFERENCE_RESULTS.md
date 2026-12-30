# Reference results and provenance

All numbers below were produced by the scripts in this repository and are also stored in
machine-readable form under `reference/`. Raw field arrays and per-run logs of the 256^2/512^2
sweeps are not committed (about 144 MB uncompressed); the compact summaries keep every
energy, topological charge, solver status and convergence measure used in the tables.

## 1. Axisymmetric Bloch profile (working point A, A2 = +0.3)

Command: `python monomer_radial_1d.py` (default weights `w_fr, w_K, w_Z = 0.3, 1, 0.3`).

Committed profile: `monomer_radial_1d_profile.txt` (2001 rows, `rho = 0..20`, `h = 0.01`).
Header values:

```
E_ex = 28.4291769   E_fr = 17.4810526   E_K = 13.5878605   E_Z = 3.8892823
E    = 63.3873723   R_half = 1.1577628  R_A = 2.0314174    (units E0, R0)
```

Grid checks (printed by the script):
- three initial radii `0.8 / 1.1 / 1.6 R0` at `h = 0.04, 0.02, 0.01` converge to the same
  minimum; `theta(0) -> pi` with second-order convergence;
- scaling check `E(theta(lambda rho)) - E(min) > 0` for `lambda = 0.9, 0.95, 1.05, 1.10`;
- linear tail `Re[C K_1(k rho)]`, `k = 1.346209 + 0.381591 i`, decay length `0.743 R0`,
  node spacing `8.23 R0` (compared with the numerical profile in the thesis record).

Independent regression `check_monomer_radial.py` (read-only, about 22 min) re-derives the
grids, energy, virial identity, Hessian spectrum, scaling and tail; the record from the
2026-12-22 run is C1-C6 PASS and C7 INFO (second tail node inside the noise floor).

## 2. Profile coefficients (working point A, A2 = +0.3)

Command: `python skyrmion_radial_profile_coeffs.py` (reference run: 2026-12-25,
`results/radial-profile-coeffs-20261225-111918/`; files copied to `reference/`).

Single-body and dipole/K values:

```
I_ex = 4.5249564    I_fr = 9.2761192    I_K = -2.1625749    I_Z = -2.0633410
Q    = -0.9999977   delta = 3.4607782
```

Two-body table `reference/two_body_coefficients.csv`:

| d | K_grid | K_hankel | D_hankel | F0ex | F1fr | F0fr | F0K |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.456635 | 9.456672 | 4.536087 | 6.950291 | 13.755808 | 9.482010 | 9.698420 |
| 2 | -0.335996 | -0.336001 | 0.686251 | 0.134740 | -5.921591 | -4.217478 | 4.789066 |
| 3 | -2.646859 | -2.646866 | -0.912477 | -1.448832 | -3.767049 | -2.199474 | 1.554499 |
| 4 | -1.189411 | -1.189413 | -0.746136 | -0.702480 | 0.327147 | 0.248798 | 0.351855 |
| 5 | -0.093452 | -0.093453 | -0.287727 | -0.179759 | 0.752024 | 0.324488 | 0.058968 |
| 6 | 0.177907 | 0.177907 | -0.044893 | -0.031096 | 0.272723 | 0.094756 | 0.007708 |
| 8 | 0.067183 | 0.067183 | 0.029525 | -0.000421 | -0.027216 | 0.002146 | 0.000072 |
| 10 | 0.008631 | 0.008631 | 0.011138 | -0.000003 | -0.009709 | 0.000018 | 0.000000 |
| 12 | 0.000640 | 0.000640 | 0.003458 | -0.000000 | -0.001148 | 0.000000 | 0.000000 |

Diagnostics stored in `reference/radial_profile_coeffs.npz` include `theta0_saved = 3.123442`
(`pi - 0.018151`, finite-grid artifact), `core_r = 0.2`, `core_terms = 5`, core fit RMS
`8.14e-5`, and tail `|residual| <= 3.2e-9` after the join at `rho = 8.5`.

## 3. A3-regularized relaxation sweep at 256^2 (working point B)

Model: periodic 4th-order lattice Laplacian, `n = 256`, `h = 0.1`, `A2 = -0.3`,
`A3 = 0.09 s`, core pins at `+/-d/2`. Stage 1: 6 `s` values x (4 single initializations +
semirigid); stage 2: 6 `s` x 6 `d` x 2 helicities = 72 pair jobs. All 72 pair jobs finished
with `status` `gtol`/`etol` and maximum reported `|g|_max <= 1.103e-7`. Full per-run data
(single energies, semirigid tables, pair `E`, `Q`, `status`, `gmax`, `seconds`) are in
`reference/sweep256_summary.json`.

Valid `J_zz(d) = [E(same) - E(opp)] / 2` (`d >= 3`; all `Q` values near `-2`):

| d | s=0.25 | s=0.28 | s=0.30 | s=0.32 | s=1/3 | s=0.40 |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | -1.392100 | -1.440555 | -1.343638 | -1.167522 | -1.013830 | +0.070073 |
| 4 | +0.601748 | +0.443831 | +0.312854 | +0.181665 | +0.098789 | -0.218895 |
| 5 | -0.180887 | -0.028507 | +0.063227 | +0.140403 | +0.183013 | +0.297523 |
| 6 | +0.040930 | -0.038622 | -0.069082 | -0.083018 | -0.084710 | -0.037719 |
| 8 | -0.021906 | -0.027697 | -0.020544 | -0.011141 | -0.004975 | +0.014997 |

Excluded `d = 2`: the same-helicity branch relaxes to `Q ~ -1` at every `s` (single-skyrmion
sector); its raw energy half-difference is kept only as `excluded_rows` in the JSON and must
not be quoted as `J_zz`. The opposite-helicity `d = 2` branch remains `Q ~ -2`, but no valid
same-helicity partner exists.

Single-skyrmion reference energies at 256^2: `s = 0.25: -839.852342`, `0.28: -836.073632`,
`0.30: -834.012337`, `0.32: -832.210049`, `1/3: -831.123428`, `0.40: -826.668147`
(`Q ~ -1` for all; `gmax <= 1.2e-7`). Semirigid (rigid superposition of the relaxed single
profile) `J_zz` values are stored under `semirigid_jzz_total`; the relaxed and semirigid signs
differ at several `(s, d)` points (for example `d = 3, s = 0.28`: relaxed `-1.440555` vs
semirigid `+0.114130`), which is why relaxation is needed.

## 4. 512^2 refinement at d = 6

Commands: same CLI with `--n 512 --h 0.1 --s 0.25` and `--s 0.28` for singles (four
initializations each) and `pair --d 6 --hel same|opp` (2026-12-28). Each 512^2 single run took
20-109 min except one contended run at 9.4 h; each pair run took 35-43 min. All outputs have
`status = etol` and `|g|_max <= 3.1e-8`.

| s | E(single) 512^2 | J_zz 256^2 | J_zz 512^2 | relative change |
|---:|---:|---:|---:|---:|
| 0.25 | -839.850738351 | +0.040930152 | +0.040761268 | -0.41% |
| 0.28 | -836.072357313 | -0.038621515 | -0.038722502 | -0.26% |

Single energies from four initializations agree to 1e-9 at fixed `(s, n)`. The 512^2 check
supports the 256^2 `d = 6` signs; it does not remove the genuine `s` dependence in the
intermediate range.

## 5. Reproduce the reference files

Prerequisites: Python 3.10+, `pip install -r requirements.txt`; run from the repository root.

```bash
# profile + coefficients (about 4 min)
python monomer_radial_1d.py                 # rewrites monomer_radial_1d_profile.txt
python skyrmion_radial_profile_coeffs.py    # writes results/radial-profile-coeffs-<stamp>/
cp results/radial-profile-coeffs-<stamp>/* reference/   # optional: replace stored reference

# 256^2 sweep, isolated output directory (per-point costs: seconds to ~2 min)
python relax_a3_arbitration.py --out relax_a3_out_repro batch --stage 1 --procs 4
python relax_a3_arbitration.py --out relax_a3_out_repro batch --stage 2 --procs 4

# single s value and 512^2 refinement example
python relax_a3_arbitration.py --out relax_a3_out_s028 --n 256 --h 0.1 single --s 0.28
python relax_a3_arbitration.py --out relax_a3_out_s028 --n 256 --h 0.1 pair --s 0.28 --d 4 --hel same
python relax_a3_arbitration.py --out relax_a3_out_512 --n 512 --h 0.1 single --s 0.28
python relax_a3_arbitration.py --out relax_a3_out_512 --n 512 --h 0.1 pair --s 0.28 --d 6 --hel opp
```

Notes:
- `pair --init single` loads `single_s<s>_p1.json` from the same `--out`; run `single` or
  `batch --stage 1` first.
- The relaxed table in `report` checks both charges and convergence before printing
  `(E_same - E_opp)/2`. All six `d = 2` comparisons in the reference sweep appear as
  `excluded`; a branch with `status=maxiter` (or any non `gtol`/`etol` status and
  `gmax >= 1e-8`) prints `not_converged`.
- Do not commit regenerated outputs under `results/` or `relax_a3_out*/`; update
  `reference/*` and `reference/MANIFEST.sha256` only deliberately.

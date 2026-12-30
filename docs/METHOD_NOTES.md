# Method notes: models, discretization, verification and boundaries

This document records how the two numerical tools work and the traps found while developing
them. It is a guide for reuse and review, not a substitute for the thesis text.

## 1. Two working points

Dimensionless units: lengths in `R0`, energy in `E0 = A_ex t`. The dimensionless weights are
collected in `w_ex, w_fr, w_a2, w_a3, w_K, w_Z, w_dip`; only the combinations below are used.

### A. Axisymmetric Bloch skyrmion of the thesis functional (1D)

`monomer_radial_1d.py` minimizes

```
E[theta] = 2*pi * int_0^inf [ theta'^2 + sin^2(theta)/rho^2
                              + w_fr * |lap m|^2
                              + w_K * sin^2(theta) + w_Z * (1 - cos(theta)) ] rho drho
```

with `m = (sin(theta) cos(phi+pi/2), sin(theta) sin(phi+pi/2), cos(theta))` and
`|lap m|^2 = (lap m_z)^2 + (lap m_phi - m_phi/rho^2)^2`. For this Bloch ansatz `div m = 0`, so
the thesis dipole term is identically zero: this is the full thesis functional restricted to
the axisymmetric Bloch sector.

Working point: `(w_fr, w_K, w_Z) = (0.3, 1.0, 0.3)` (denoted `A2 = +0.3` in the thesis).

Discretization: conservative finite differences on `rho_i = i h`, sparse operators `D` and
`L = (1/rho) d/drho (rho d/drho)`, trapezoid quadrature, `theta` in float64. Because every
energy channel is a quadratic form `m^T Q m`, the exact gradient and Hessian-vector products
follow from `Q`; the solver is `scipy.optimize.minimize(..., method="trust-ncg")`.

Self-checks printed on every run: operator truncation errors `[S1]`, gradient and
Hessian-vector finite differences `[S2]`, P1 continuum limits `[S3]`, channel scaling
`[S4]`, three initial radii and domain checks `[M]`, profile checks `[P]`.

Reference profile (`monomer_radial_1d_profile.txt`, `h = 0.01`, 2001 points, `rho_max = 20`):
`E_ex = 28.4291769`, `E_fr = 17.4810526`, `E_K = 13.5878605`, `E_Z = 3.8892823`,
`E = 63.3873723`, `R_half = 1.1577628`, `R_A = 2.0314174`. The virial identity
`2 E_fr = 2 (E_K + E_Z)` closes to `1.1e-4` at `h = 0.01` and improves by a factor of 4 under
grid halving. `check_monomer_radial.py` is an independent read-only regression (C1-C7,
about 22 min on the reference machine).

### B. A3-regularized relaxation at the A2 < 0 working point (2D periodic)

`relax_a3_arbitration.py` minimizes

```
E[m] = w_ex  int |grad m|^2      + w_a2 int (lap m)^2      + w_a3 int |grad lap m|^2
     - w_K   int m_z^2           - w_Z  int m_z
     + w_dip (1/(8*pi)) int int sigma(r) sigma(r') / |r-r'|
```

with `sigma = -div m`, weights `(w_ex, w_a2, w_K, w_Z, w_dip) = (1, -0.3, 1, 0.3, 1)` and
`w_a3 = A3 = s * A2^2 / A = 0.09 s`. `s >= 1/4` is required for a bounded dispersion
`e(k) = k^2 + A2 k^4 + A3 k^6`; `1/4 <= s < 1/3` is the soft-mode window, `s >= 1/3` is
monotonic. The reported values are `J_zz(d) = [E(+,+) - E(+,-)] / 2` with the two core points
(`m = -zhat`, the `m_z = -1` cells) pinned at `x = -d/2` and `x = +d/2`, and helicities
`phi_1 = phi_2 = +pi/2` ("same") vs. `phi_1 = +pi/2, phi_2 = -pi/2` ("opp").

Discretization (periodic, `n x n`, `h`):
- Exchange channels use the Fourier symbol of the positive fourth-order periodic lattice
  Laplacian, `lambda(k) = (4/h^2) [q_x (1 + q_x/3) + q_y (1 + q_y/3)]` with
  `q_i = sin^2(k_i h/2)`. The function `exchange_symbol` applies the fourth-order correction
  separately on each axis before adding the symbols. The three gradient channels are `lambda`,
  `lambda^2`, `lambda^3`; hence `|grad m|^2 -> lambda`, `(lap m)^2 -> lambda^2`,
  `|grad lap m|^2 -> lambda^3`.
- The dipole channel uses fourth-order finite-difference `D_x, D_y` for `sigma` and periodic
  FFT convolution with the cell-averaged `1/r` kernel (`3.5254944/h` at the origin).
- Minimizer: Riemannian L-BFGS on the unit-sphere constraint with an FFT preconditioner
  built from the same `lambda` polynomial, followed by a projected Newton-CG polish
  (`hess_vec` reuses the quadratic energy). Core pins are exact constraints on the two cells.

Self-check: `python relax_a3_arbitration.py selftest-periodic` (fast, 64^2, about seconds)
checks (1) constant, Nyquist-x and Nyquist-xy energy coefficients against the lambda
polynomial, (2) directional finite difference vs. gradient and Hessian-vector product,
(3) discrete ferromagnetic stability for all `s`, (4) a 64^2 pinned minimizer smoke solve.

Batch workflow: `batch --stage 1` runs singles (`p1`, `p1 x0.7`, `p1 x1.4`, `bp`) and
semirigid tables for each `s`; `batch --stage 2` runs the `same`/`opp` pairs for `d` in
`D_LIST` (requires stage-1 singles in the same `--out`). Use `--s <value>` for one `s`,
`--procs <N>` for parallelism, and `--out <dir>` to isolate runs. Global options
(`--out`, `--n`, `--h`, `--quiet`) must precede the subcommand; the batch launcher already
does this.

## 2. Profile-to-coefficient adapter

`skyrmion_radial_profile_coeffs.py` reads `monomer_radial_1d_profile.txt` and computes the
single-body integrals and two-body coefficients used by the thesis coefficient pipeline. It
never overwrites `skyrmion_theta_coeffs.npz`; every run writes a fresh directory
`results/radial-profile-coeffs-<timestamp>/` with `radial_profile_coeffs.npz` and
`two_body_coefficients.csv`.

Profile representation (`build_profile`):
- `rho in [0, 0.2]`: odd-power regular expansion `theta = pi - sum c_k (rho/0.2)^(2k+1)`,
  `k = 0..4`, matched to the spline value, first and second derivative at `rho = 0.2`.
  The saved `theta(0)` (3.12344) is a finite-grid artifact (`pi - 0.01815`); the continuum
  boundary `theta(0) = pi` is used instead.
- `rho in [0.05, 8.5]`: not-a-knot cubic spline through the tabulated values.
- `rho > 8.5`: fitted `Re[C K_1(k rho)]` tail; the complex `k` solves the linearized tail
  equation, `k = 1.3462089 + 0.3815910 i` at the working point, fitted on `[7.5, 8.5]`.
- `A(rho), B(rho), S(rho)` are evaluated analytically from `theta, theta', theta''`, with
  local small-radius series to avoid cancellation.

Integrals: single-body integrals use an explicit composite trapezoid grid on `[0, 100]`
(20001 points) in the reference run; dipole/K functions use Hankel transforms (`kmax = 100`,
`nk = 8000`, `rmax = 20`, `nr = 12000`); the two-body grid uses `Rmax = 20`, `Nr = 4001`,
`Nth = 560`. The periodic angular quadrature was fixed to `(2*pi/N_th) * sum(F*R)`;
`quad err nan` in the old printout only means the trapezoid branch has no error estimate.

Reference values (`A2 = +0.3`): `I_ex = 4.5249564`, `I_fr = 9.2761192`, `I_K = -2.1625749`,
`I_Z = -2.0633410`, `Q = -0.9999977`, `delta = 3.4607782`; full `d = 1..12` table in
`reference/two_body_coefficients.csv`.

## 3. Pitfalls and methodological boundaries

### 3.1 MuMax3: do not use `Run()` for the fourth-order frustrated term

During the A2 < 0 arbitration we tried MuMax3 with a custom field term for
`A2 |lap m|^2` (`A2 = +0.3` as a well-posed test variant; `A2 = 0` as a collapse control).
Observations (reference machine, 2026-12/13):
- `Run()` with explicit time integration is impractically stiff: one `0.25 ns` segment took
  about 6 h; the full 36-segment schedule was projected at about 9 days. The fourth-order
  gradient term forces a grid-scale time step.
- `Relax()` / `Minimize()` return when their stopping heuristics trigger, not when
  convergence is certified. `A2 = +0.3` runs stopped with `maxTorque ~ 0.045 T` at three
  different final radii (0.63, 1.02, 2.00 R0), i.e. not converged; `A2 = 0`, `Relax()` stopped
  at `4e-3 T` with `|Q| ~ 0.999` before the collapse completed.
- `A2 = 0` collapsed to the uniform state for all three seeds: there is no monomer at
  `A2 = 0` (the exchange term is scale-invariant in 2D; only `A2 > 0` and the K/Z/dipole
  terms balance the Derrick scaling). `A2 > 0` is the necessary side for a finite-size
  monomer in the truncated functional.

Use the L-BFGS + Newton-CG minimizer in `relax_a3_arbitration.py` and check `status`
(`gtol`/`etol`), `|g|_max`, topological charge `Q`, and the virial/scaling residuals. Treat
a MuMax3 "finished" message as non-convergence evidence until checked.

### 3.2 Periodic fourth-order lattice Laplacian avoids the checkerboard instability

The first A3 implementation used open-boundary centered differences:
- `E_A3 = ||L^2 m||^2` behaved as `k^8`, while the preconditioner/analysis assumed `k^6`.
- With a centered-difference `L`, the symbol vanishes at the Nyquist mode, so the discrete
  operator is not a faithful positive regularization. The old 128^2 runs failed
  (`Q = -2.51`, huge `|g|`), and a direct perturbation showed a unit-amplitude checkerboard
  mode with energy `-320332`, while the idealized stability check reported `+1.15`.
- The fix was a periodic FFT symbol `lambda` with `lambda, lambda^2, lambda^3` channels and
  the consistent gradient/adjoint and preconditioner. After the fix, the same 128^2 run
  converged in 7 s (`E = -197.099981722`, `Q = -0.999860`); 256^2 converged in 91 s
  (`E = -836.073632093`, `|g|max = 9.34e-11`).
- `selftest-periodic` permanently checks constant/Nyquist energies against the polynomial,
  finite differences, Hessian-vector products, FM stability, and a 64^2 smoke solve.

### 3.3 `d = 2` same-helicity leaves the two-skyrmion sector

At `d = 2`, for every `s` in `{0.25, 0.28, 0.30, 0.32, 1/3, 0.40}`, the same-helicity pair
relaxes to `Q ~ -1` (e.g. `-0.99987`, `d_eff ~ 3.36` for `s = 0.28`): the two cores merge into
one skyrmion. The opposite-helicity `d = 2` branch stays near `Q ~ -2` (`d_eff ~ 2.18`), but
there is no same-helicity partner for a valid `J_zz`. Therefore:
- the physical `J_zz` table contains only `d >= 3` (`30` valid entries in
  `reference/sweep256_summary.json`), and the six `d = 2` rows are kept separately under
  `excluded_rows`;
- `relax_a3_arbitration.py report` checks `|Q + 2| <= 0.05` and convergence on both relaxed
  branches at each distance. It prints `excluded` if either charge fails this check or is
  unavailable, `not_converged` if either branch has `status` not in `gtol`/`etol` and
  `gmax >= 1e-8` (the same criterion the `pair`/`single` exit code uses), and `--` if a branch
  is missing. The rigid and semirigid comparisons are separate.

### 3.4 `J_zz(d)` sign is not robust against the A3 parameter `s`

Within the scanned window `0.25 <= s <= 0.40` (256^2):
- `d = 3`: negative for `s <= 1/3`, turns positive at `s = 0.40` (`+0.070`);
- `d = 4`: positive through `s = 1/3` (`+0.0988`), turns negative at `s = 0.40` (`-0.219`);
- `d = 5`: negative at `s = 0.25/0.28`, crosses to positive by `s = 0.30`;
- `d = 6`: non-monotonic (`+0.041` at 0.25, `-0.039` at 0.28, `-0.085` at 1/3, `-0.038` at 0.40);
- `d = 8`: small, near zero, turns positive at `s = 0.40`.

Refinement at `n = 512, d = 6` (2026-12-28):
- `s = 0.25`: `J_zz(512^2) = +0.040761268` vs `+0.040930152` at 256^2 (`-0.41%`);
- `s = 0.28`: `J_zz(512^2) = -0.038722502` vs `-0.038621515` at 256^2 (`-0.26%`).

So the 256^2 signs at `d = 6` are stable under refinement, while the sign dependence on `s`
at intermediate `d` is a real model dependence of the A3-regularized working point. These
numbers are not predictions for a material and should not be presented as such. In
particular, the recorded `A2 = -0.3` working point is a continuum model whose lattice
realization would require a much smaller `|A2| / (A R0^2)` or a lattice-scale treatment.

### 3.5 Profile and coefficient gotchas

- Finite-grid `theta(0)` is not `pi`; do not feed the raw `rho = 0` value into continuum
  formulas. The adapter uses the analytic regular core expansion.
- The far tail is oscillatory (`Re[C K_1(k rho)]`), not a pure exponential; fitting it with a
  real exponential gives the wrong amplitude/phase.
- The recorded rigid `C(d)` table from the default `two_body_grid` (`Nth = 560`) is limited
  by angular resolution: it is 1.1-7.2% low in magnitude for `d = 3..8` relative to the
  converged 1024^2 Cartesian values (signs unchanged). `relax_a3_arbitration.py` stores both
  `RIGID_C_REC` (recorded, `Nth = 560`) and `RIGID_C` (converged); do not mix them.
- The first cavity/profile coefficient table should be compared only against its own
  working point (`A2 = +0.3`) and not against the `A2 = -0.3` periodic relaxation results.

## 4. Verification summary

| Check | Command | Cost | Reference result |
|---|---|---|---|
| Static audit (hashes, AST, table consistency) | `python checks/static_check.py` | instant | PASS (see script) |
| Periodic discretization self-test | `python relax_a3_arbitration.py selftest-periodic` | seconds | PASS (64^2) |
| 1D radial solver self-checks + profile | `python monomer_radial_1d.py` | tens of minutes on CPU | see section 1A |
| 1D independent regression C1-C7 | `python check_monomer_radial.py` | about 22 min | C1-C6 PASS, C7 INFO |
| Profile -> coefficient table | `python skyrmion_radial_profile_coeffs.py` | about 4 min | reference CSV reproduced |
| 256^2 relaxation sweep | `relax_a3_arbitration.py batch --stage 1/2` | per point seconds-minutes | 6 singles + 6 semirigid + 72 pairs |
| 512^2 refinement (`d = 6`) | `relax_a3_arbitration.py --n 512 ...` | 19-72 min per run | agrees with 256^2 to 0.5% |

## 5. Explicit non-claims

- This repository does not contain the analytic derivation, proofs, or the Berry-boundary part
  of the thesis.
- The numerical results are model calculations at declared working points. No material
  constants are fitted and no experimental comparison is claimed.
- `A3` is a bounded UV regularization of an otherwise unbounded `A2 < 0` continuum functional;
  conclusions are restricted to the stated `s` window and grid unless explicitly extended.

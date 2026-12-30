# Skyrmion Helicity Coupling — Numerical Tools

Code-availability package for an undergraduate thesis on the analytical construction of
two-skyrmion helicity coupling in DMI-free frustrated magnets. This repository contains the
numerical solvers and reference checks that support the static-potential and relaxation
arguments. It is **not** the thesis text and does not contain the unpublished analytic
derivation.

## Scope: two working points (do not mix them)

| | Working point A | Working point B |
|---|---|---|
| Purpose | 1D radial profile of an axisymmetric Bloch skyrmion; profile-to-coefficient pipeline | 2D relaxation arbitration of `J_zz(d)` at the `A2 < 0` working point |
| Parameters | thesis functional with `(w_ex, w_fr, w_K, w_Z) = (1, 0.3, 1, 0.3)` (`A2 = +0.3` as `w_fr`) | `(w_ex, w_A2, w_K, w_Z, w_dip) = (1, -0.3, 1, 0.3, 1)`, regularized by `A3 = s * A2^2 = 0.09 s`, `s >= 1/4` |
| Code | `monomer_radial_1d.py`, `check_monomer_radial.py`, `skyrmion_radial_profile_coeffs.py`, `skyrmion_theta_coeffs.py` | `relax_a3_arbitration.py` (periodic 4th-order lattice discretization) |
| Grid | 1D, `h = 0.01`, `rho_max = 20 R0` for the reference profile | 2D periodic, `n = 256`, `h = 0.1` (subset refined at `n = 512`) |

Numbers from A and B belong to different models; never compare or mix them directly.

## Repository layout

```
monomer_radial_1d.py                1D radial Newton-CG solver; writes monomer_radial_1d_profile.txt
check_monomer_radial.py             read-only C1-C7 regression check of the profile/solver (~22 min)
relax_a3_arbitration.py             2D periodic A3-regularized relaxation, CLI + selftest-periodic
skyrmion_theta_coeffs.py            coefficient module (profile integrals, Hankel dipole/K, two-body grid)
skyrmion_radial_profile_coeffs.py   profile adapter: core expansion + spline + K1 tail, writes results/
monomer_radial_1d_profile.txt       reference relaxed profile (2001 points, rho = 0..20, h = 0.01)
requirements.txt                    numpy, scipy, sympy
reference/                          committed reference outputs, compact summaries and SHA-256 manifest
  radial_profile_coeffs.npz         reference coefficient arrays
  two_body_coefficients.csv         reference two-body coefficient table, d = 1..12
  sweep256_summary.json             256^2 sweep table (6 s values x 6 distances x 2 helicities)
  refine512_summary.json            512^2 refinement at d = 6, s = 0.25 and 0.28
  MANIFEST.sha256                   SHA-256 of code, profile and reference data files
checks/static_check.py              stdlib-only static audit (no numpy/scipy/sympy, no simulation)
docs/METHOD_NOTES.md                models, discretization, verification and pitfalls
docs/REFERENCE_RESULTS.md           reference numbers, provenance and how to reproduce
docs/AI_AGENT_PROMPT.md             copy-paste prompt for another AI agent (static audit only)
AGENTS.md                           instructions auto-read by coding agents
.github/ISSUE_TEMPLATE/             GitHub issue template that preloads the AI-agent prompt
```

## Environment

Python 3.10+; the reference runs used Python 3.11 and 3.13 with

```
numpy >= 2.0      (tested 2.2.5 / 2.2.6)
scipy >= 1.10     (tested 1.17.1)
sympy >= 1.12     (tested 1.14.0)
```

Install: `python -m pip install -r requirements.txt`.

## Quick start

Run from the repository root. Most commands write to timestamped or separate folders; the one
exception is `monomer_radial_1d.py`, which rewrites `monomer_radial_1d_profile.txt` in the current
directory (run it in a scratch directory if you want to keep the committed reference untouched).

```bash
# 0. Static audit: stdlib only, instant, no numerical computation (safe on any machine)
python checks/static_check.py

# 1. Fast periodic-discretization self-test (~seconds; 64^2 smoke)
python relax_a3_arbitration.py selftest-periodic

# 2. Reference 1D profile (writes ./monomer_radial_1d_profile.txt, overwrites the committed copy;
#    tens of minutes on CPU)
python monomer_radial_1d.py

# 3. Extended read-only regression of the 1D profile (about 22 min)
python check_monomer_radial.py

# 4. Profile -> coefficients (about 4 min; writes results/radial-profile-coeffs-<timestamp>/)
python skyrmion_radial_profile_coeffs.py

# 5. Single-point 2D relaxation at s = 0.28 (256^2; writes relax_a3_out/)
python relax_a3_arbitration.py single --s 0.28
python relax_a3_arbitration.py pair --s 0.28 --d 4 --hel same   # needs single first
python relax_a3_arbitration.py pair --s 0.28 --d 4 --hel opp
```

`pair --init single` (default) loads `single_s<s>_p1.json` from the same `--out` directory, so a
`single` run for the same `s` must exist first. `batch --stage 1` runs the singles and semirigid
tables; `batch --stage 2` runs the pair jobs. For a single `s` value use `--s <value>`, e.g.
`python relax_a3_arbitration.py batch --stage 1 --s 0.28 --procs 4`. Use `--out <dir>` to keep
each sweep isolated.

`monomer_radial_1d.py` takes optional positional weights `w_fr w_K w_Z` (default `0.3 1 0.3`);
with no arguments it runs the self-checks and the working-point solve and writes the profile in
the current directory.

## Headline results

- Axisymmetric Bloch profile at `h = 0.01`: `E = 63.387372`, `R_half = 1.15776 R0`, `Q = -1`.
  Three initial radii converge to the same solution. The virial identity `2 E_fr = 2 (E_K + E_Z)`
  holds for the captured dipole-free sector. See `docs/REFERENCE_RESULTS.md`.
- Profile coefficients (`A2 = +0.3`): single-body `I_ex = 4.524956`, `I_fr = 9.276119`,
  `I_K = -2.162575`, `I_Z = -2.063341`, `Q = -0.999998`, `delta = 3.460778`; two-body coefficients
  for `d = 1..12` are in `reference/two_body_coefficients.csv`.
- A3-regularized relaxation (`A2 = -0.3`, 256^2, periodic): `J_zz(d) = [E(++) - E(+-)] / 2` is
  reported for `d = 3..8` and six `s` values in `reference/sweep256_summary.json`. `d = 2` is
  excluded because the same-helicity branch relaxes into the `Q ~ -1` sector. The sign of `J_zz`
  at intermediate `d` changes with `s`; these are model results, not material predictions.

## Pitfalls that matter (read before changing or reusing the code)

1. **Do not use MuMax3 `Run()` with the fourth-order frustrated term.** Explicit time stepping of
   the `A2 |lap m|^2` term is extremely stiff (about 6 h for a 0.25 ns segment vs. an estimated
   9 days for 36 segments). `Relax()` / `Minimize()` can also return early without convergence.
   Details and observations: `docs/METHOD_NOTES.md`.
2. **Periodic fourth-order lattice Laplacian, not centered differences.** The earlier open-boundary
   centered-difference `A3` discretization produced a checkerboard (Nyquist) instability. The code
   uses the positive periodic symbol `lambda` with consistent `lambda`, `lambda^2`, `lambda^3`
   channels in energy, gradient and preconditioner. `selftest-periodic` checks constant/Nyquist
   energies, finite differences, Hessian-vector products, stability and a 64^2 smoke solve.
3. **`d = 2` same-helicity is not a two-skyrmion state.** For every `s`, it relaxes to `Q ~ -1`
   (`d_eff ~ 3.4`). The relaxed table in `report` prints a number only when both branches are in
   the two-skyrmion sector (`|Q + 2| <= 0.05`) and both converged (`status` `gtol`/`etol`, or
   `gmax < 1e-8`); otherwise it marks the cell `excluded` / `not_converged`. A missing pair is
   shown as `--`. The raw half-differences remain available in
   `reference/sweep256_summary.json` under `excluded_rows`.
4. **`J_zz` sign is not robust against `A3` in the intermediate range.** At `d = 3` it turns
   positive at `s = 0.40`, at `d = 4` it turns negative at `s = 0.40`, at `d = 5` it crosses near
   `s = 0.30`; `d = 6` is non-monotonic. A 512^2 check at `d = 6` (`s = 0.25, 0.28`) agrees with
   256^2 to within 0.5%.
5. **Profile boundary artifact and asymptotic tail.** The saved `theta(0)` on the finite grid is
   about `pi - 0.01815`; the adapter uses the continuum regular core expansion. The far tail is an
   oscillatory `Re[C K_1(k rho)]` decay, not a pure exponential. The adapter joins it smoothly at
   `rho = 8.5` using the fit window `7.5..8.5`.
6. **Recorded rigid `C(d)` table vs converged value.** The default `two_body_grid` uses `Nth = 560`;
   the recorded table is 1.1-7.2% low in magnitude relative to a converged 1024^2 Cartesian value
   (signs unchanged). Use converged values for comparisons; see `docs/METHOD_NOTES.md`.

## For AI agents / external reviewers

Heavy runs were executed offline; this workflow is not meant to be smoke-tested across machines.
If you are an AI agent asked to inspect this repository, follow `docs/AI_AGENT_PROMPT.md`: perform
**static, read-only checks only** (run `python checks/static_check.py`, read the docs and manifest,
report). Do not execute the numerical scripts or install packages. `AGENTS.md` carries the same
rule, and the GitHub issue template `agent-static-audit` preloads the prompt.

## License

MIT; see `LICENSE`.

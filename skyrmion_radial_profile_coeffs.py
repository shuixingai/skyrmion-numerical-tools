#!/usr/bin/env python
"""Compute coefficient functions from the relaxed radial profile.

The input profile is the A2=+0.3 axisymmetric Bloch solution. The core is
regularized with an odd-power radial expansion, the resolved middle is a
cubic spline, and the noisy far tail is continued with the fitted K1 law.
This script writes new results under results/ and never touches the legacy NPZ.
"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import kv

import skyrmion_theta_coeffs as coeffs


ROOT = Path(__file__).resolve().parent
PROFILE_PATH = ROOT / "monomer_radial_1d_profile.txt"
WEIGHTS = (0.3, 1.0, 0.3)
DVALS = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0])
CORE_R = 0.2
CORE_TERMS = 5
SPLINE_LO = 0.05
TAIL_R = 8.5
TAIL_FIT_LO = 7.5
TAIL_FIT_HI = 8.5
AXIS_CUTOFF = 1e-5
INTEGRATION_RMAX = 40.0
INTEGRATION_N = 40001


def _real_array(value):
    return np.asarray(value, dtype=float)


def _tail_parameters(weights=WEIGHTS):
    w_fr, w_k, w_z = weights
    disc = 1.0 - 4.0 * w_fr * (w_k + 0.5 * w_z)
    beta = (1.0 + 1j * np.sqrt(-disc)) / (2.0 * w_fr)
    wave = np.sqrt(beta)
    if wave.real <= 0.0:
        wave = -wave
    return wave


def build_profile(path=PROFILE_PATH, core_r=CORE_R, core_terms=CORE_TERMS,
                  spline_lo=SPLINE_LO, tail_r=TAIL_R,
                  tail_fit_lo=TAIL_FIT_LO, tail_fit_hi=TAIL_FIT_HI,
                  weights=WEIGHTS):
    """Return smooth Bloch profile callables and diagnostics.

    For a regular axisymmetric Bloch texture, ``theta = pi - a*r + O(r**3)``;
    the saved value at rho=0 is a finite-grid boundary artifact and is not used
    as the continuum core value.
    """
    data = np.loadtxt(path, comments="#", dtype=float)
    if data.ndim != 2 or data.shape[1] != 2 or data.shape[0] < 100:
        raise ValueError("profile must be a two-column radial table")
    rho, theta = data.T
    if not np.all(np.isfinite(data)) or np.any(np.diff(rho) <= 0.0):
        raise ValueError("profile values must be finite with increasing rho")
    steps = np.diff(rho)
    if not np.allclose(steps, steps[0], rtol=1e-8, atol=1e-12):
        raise ValueError("profile radial grid must be uniform")
    if not (rho[0] == 0.0 and rho[-1] >= 13.0):
        raise ValueError("profile must start at rho=0 and include the resolved tail")
    if not (spline_lo < core_r < tail_fit_lo < tail_fit_hi <= rho[-1]):
        raise ValueError("core, spline, and tail intervals are inconsistent")
    if core_terms < 4:
        raise ValueError("at least four odd-power terms are required for C2 matching")

    wave = _tail_parameters(weights)
    tail_mask = (rho >= tail_fit_lo) & (rho <= tail_fit_hi)
    tail_basis = np.column_stack((kv(1, wave * rho[tail_mask]).real,
                                  -kv(1, wave * rho[tail_mask]).imag))
    tail_coeff, _, _, _ = np.linalg.lstsq(tail_basis, theta[tail_mask], rcond=None)
    tail_complex = complex(tail_coeff[0], tail_coeff[1])

    spline_mask = (rho >= spline_lo) & (rho <= tail_r)
    spline = CubicSpline(rho[spline_mask], theta[spline_mask], bc_type="not-a-knot")
    powers = 2 * np.arange(core_terms, dtype=int) + 1
    core_mask = (rho >= spline_lo) & (rho <= core_r)
    x = rho[core_mask] / core_r
    design = x[:, None] ** powers[None, :]
    match = np.vstack((np.ones(core_terms),
                       powers / core_r,
                       powers * (powers - 1) / core_r**2))
    target = np.array([np.pi - float(spline(core_r)),
                       -float(spline(core_r, 1)),
                       -float(spline(core_r, 2))])
    base, _, _, _ = np.linalg.lstsq(match, target, rcond=None)
    _, singular, vh = np.linalg.svd(match, full_matrices=True)
    rank = int(np.sum(singular > singular[0] * 1e-12))
    null = vh[rank:].T
    if null.shape[1]:
        free, _, _, _ = np.linalg.lstsq(
            design @ null, (np.pi - theta[core_mask]) - design @ base, rcond=None)
        core_coeff = base + null @ free
    else:
        core_coeff = base

    def core_values(r, derivative=0):
        r = _real_array(r)
        x = r / core_r
        if derivative == 0:
            out = np.pi - np.sum(core_coeff * x[..., None] ** powers, axis=-1)
        elif derivative == 1:
            out = -np.sum(core_coeff * (powers / core_r)
                          * x[..., None] ** (powers - 1), axis=-1)
        elif derivative == 2:
            active = powers >= 3
            if np.any(active):
                out = -np.sum(
                    core_coeff[active]
                    * (powers[active] * (powers[active] - 1) / core_r**2)
                    * x[..., None] ** (powers[active] - 2), axis=-1)
            else:
                out = np.zeros_like(r)
        else:
            raise ValueError("only derivatives 0, 1, and 2 are supported")
        return out

    def tail_values(r, derivative=0):
        r = _real_array(r)
        z = wave * r
        if derivative == 0:
            value = tail_complex * kv(1, z)
        elif derivative == 1:
            value = tail_complex * wave * (-kv(0, z) - kv(1, z) / z)
        elif derivative == 2:
            value = tail_complex * wave**2 * (
                kv(1, z) + kv(0, z) / z + 2.0 * kv(1, z) / z**2)
        else:
            raise ValueError("only derivatives 0, 1, and 2 are supported")
        return np.real(value)

    def evaluate(r, derivative=0):
        r = _real_array(r)
        if np.any(r < 0.0):
            raise ValueError("rho must be non-negative")
        shape = r.shape
        flat = r.reshape(-1)
        out = np.empty_like(flat)
        core = flat < core_r
        mid = (flat >= core_r) & (flat <= tail_r)
        tail = flat > tail_r
        if np.any(core):
            out[core] = core_values(flat[core], derivative)
        if np.any(mid):
            out[mid] = spline(flat[mid], nu=derivative)
        if np.any(tail):
            out[tail] = tail_values(flat[tail], derivative)
        return out.reshape(shape)

    def ab_values(r):
        r = _real_array(r)
        core_slope = core_coeff[0] / core_r
        small = r <= AXIS_CUTOFF
        rs = np.maximum(r, AXIS_CUTOFF)
        th = evaluate(rs, 0)
        thp = evaluate(rs, 1)
        thpp = evaluate(rs, 2)
        sine, cosine = np.sin(th), np.cos(th)
        av = (thpp * cosine - thp**2 * sine + thp * cosine / rs
              - sine / rs**2)
        bv = (-thpp * sine - thp**2 * cosine - thp * sine / rs)
        # Evaluate the regular local expansion below the cutoff to avoid
        # cancellation in sin(theta)/rho and sin(theta)/rho**2.
        a = core_coeff[0] / core_r
        b = core_coeff[1] / core_r**3 if core_terms > 1 else 0.0
        c = core_coeff[2] / core_r**5 if core_terms > 2 else 0.0
        local_r = r
        # f = sin(theta) = a*r + p*r**3 + q*r**5 + O(r**7)
        # z = cos(theta) = -1 + z2*r**2 + z4*r**4 + O(r**6)
        p3 = b - a**3 / 6.0
        p5 = c - 0.5 * a**2 * b + a**5 / 120.0
        z2 = 0.5 * a**2
        z4 = a * b - a**4 / 24.0
        local_s = (2.0 * a + (4.0 * b - 2.0 * a**3 / 3.0) * local_r**2)
        local_a = 8.0 * p3 * local_r + 24.0 * p5 * local_r**3
        local_b = 2.0 * a**2 + (16.0 * z4) * local_r**2
        av = np.where(small, local_a, av)
        bv = np.where(small, local_b, bv)
        av = np.where(r <= 1e-12, 0.0, av)
        bv = np.where(r <= 1e-12, 2.0 * core_slope**2, bv)
        return av, bv

    def s_values(r):
        r = _real_array(r)
        core_slope = core_coeff[0] / core_r
        small = r <= AXIS_CUTOFF
        rs = np.maximum(r, AXIS_CUTOFF)
        value = evaluate(rs, 1) * np.cos(evaluate(rs, 0)) + np.sin(evaluate(rs, 0)) / rs
        a = core_slope
        b = core_coeff[1] / core_r**3 if core_terms > 1 else 0.0
        c = core_coeff[2] / core_r**5 if core_terms > 2 else 0.0
        local_r = r
        local_th = np.pi - a * local_r - b * local_r**3 - c * local_r**5
        local_thp = -a - 3.0 * b * local_r**2 - 5.0 * c * local_r**4
        local_value = local_thp * np.cos(local_th) + np.sin(local_th) / np.maximum(local_r, 1e-300)
        local_value = np.where(r <= 1e-12, 2.0 * core_slope, local_value)
        return np.where(small, local_value, value)

    fn = {"th": lambda r: evaluate(r, 0),
          "thp": lambda r: evaluate(r, 1),
          "thpp": lambda r: evaluate(r, 2),
          "S": s_values,
          "AB": ab_values,
          "radial_grid": np.linspace(0.0, max(100.0, rho[-1]), 20001)}

    core_residual = core_values(rho[core_mask]) - theta[core_mask]
    tail_check = (rho >= tail_fit_hi) & (rho <= 13.7)
    tail_residual = tail_values(rho[tail_check]) - theta[tail_check]
    diagnostics = {
        "rows": int(data.shape[0]),
        "rho_min": float(rho[0]),
        "rho_max": float(rho[-1]),
        "grid_step": float(steps[0]),
        "theta0_saved": float(theta[0]),
        "theta0_continuum": float(np.pi),
        "theta0_saved_minus_pi": float(theta[0] - np.pi),
        "core_r": float(core_r),
        "core_terms": int(core_terms),
        "core_slope_magnitude": float(core_coeff[0] / core_r),
        "core_fit_rms": float(np.sqrt(np.mean(core_residual**2))),
        "core_fit_max_abs": float(np.max(np.abs(core_residual))),
        "core_coefficients": core_coeff.copy(),
        "spline_lo": float(spline_lo),
        "tail_r": float(tail_r),
        "tail_fit_lo": float(tail_fit_lo),
        "tail_fit_hi": float(tail_fit_hi),
        "tail_k_real": float(wave.real),
        "tail_k_imag": float(wave.imag),
        "tail_c_real": float(tail_complex.real),
        "tail_c_imag": float(tail_complex.imag),
        "tail_fit_max_abs_after_join": float(np.max(np.abs(tail_residual))),
        "tail_fit_rms_after_join": float(np.sqrt(np.mean(tail_residual**2))),
        "theta_at_core_join_residual": float(fn["th"](core_r) - spline(core_r)),
        "thp_at_core_join_residual": float(fn["thp"](core_r) - spline(core_r, 1)),
        "thpp_at_core_join_residual": float(fn["thpp"](core_r) - spline(core_r, 2)),
        "theta_at_tail_join_residual": float(fn["th"](tail_r) - spline(tail_r)),
        "thp_at_tail_join_residual": float(fn["thp"](tail_r) - spline(tail_r, 1)),
        "thpp_at_tail_join_residual": float(fn["thpp"](tail_r) - spline(tail_r, 2)),
    }
    return fn, diagnostics


def _fresh_output_dir():
    root = ROOT / "results"
    root.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("radial-profile-coeffs-%Y%m%d-%H%M%S")
    out = root / stamp
    suffix = 1
    while out.exists():
        out = root / (stamp + "-%02d" % suffix)
        suffix += 1
    out.mkdir()
    return out


def _save_csv(path, dvals, two_body, dipole):
    fields = ["d", "K_grid", "K_hankel", "D_hankel", "F0ex", "F1fr", "F0fr", "F0K"]
    with path.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, d in enumerate(dvals):
            row = {"d": float(d), "K_grid": two_body[i]["K"],
                   "K_hankel": dipole["Kh"][i], "D_hankel": dipole["D"][i]}
            row.update({key: two_body[i][key] for key in ("F0ex", "F1fr", "F0fr", "F0K")})
            writer.writerow(row)


def run():
    fn, diagnostics = build_profile()
    single = coeffs.single_body(fn)
    delta, dip_d, kh = coeffs.dipole_and_K(
        lambda r: coeffs.S_of(fn, r), DVALS, kmax=100.0, nk=8000,
        rmax=20.0, nr=12000)
    two_body = [coeffs.two_body_grid(fn, float(d), Rmax=20.0,
                                     Nr=4001, Nth=560) for d in DVALS]
    dipole = {"delta": float(delta), "D": dip_d, "Kh": kh}

    results_dir = _fresh_output_dir()
    npz_path = results_dir / "radial_profile_coeffs.npz"
    csv_path = results_dir / "two_body_coefficients.csv"
    np.savez(npz_path, dvals=DVALS, **{"single_" + key: value
              for key, value in single.items()}, delta=delta, D=dip_d, Kh=kh,
             **{key: np.array([row[key] for row in two_body])
                for key in ("K", "F0ex", "F1fr", "F0fr", "F0K")},
             **{"diag_" + key: value for key, value in diagnostics.items()
                if np.isscalar(value)})
    _save_csv(csv_path, DVALS, two_body, dipole)

    print("profile:", PROFILE_PATH)
    print("weights (w_fr, w_K, w_Z):", WEIGHTS)
    print("interpolation diagnostics:")
    for key, value in diagnostics.items():
        if key != "core_coefficients":
            print("  %s = %s" % (key, value))
    print("single-body coefficients:")
    for key in ("I_ex", "I_fr", "I_K", "I_Z", "Q"):
        print("  %s = %.12g (quad err %.3g)" % (key, single[key], single[key + "_err"])
              if key != "Q" else "  Q = %.12g" % single[key])
    print("  delta = %.12g" % delta)
    print("two-body coefficients:")
    print("  d          K_grid      K_hankel       D_hankel         F0ex         F1fr         F0fr          F0K")
    for i, d in enumerate(DVALS):
        row = two_body[i]
        print("  %4.1f %12.6g %12.6g %12.6g %12.6g %12.6g %12.6g %12.6g" %
              (d, row["K"], kh[i], dip_d[i], row["F0ex"], row["F1fr"],
               row["F0fr"], row["F0K"]))
    print("saved:", npz_path)
    print("saved:", csv_path)
    return npz_path, csv_path


if __name__ == "__main__":
    run()

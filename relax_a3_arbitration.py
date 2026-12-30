# A3-regularized relaxation arbitration of J_zz(d) at the A2 < 0 working point.
#
# NEW FILE.  relax_skyrmion.py and every other existing script are NOT modified.
#
# Question: does the sign and the size of J_zz = C(d) survive when the two
# skyrmions are allowed to relax in the recorded model A2 < 0, regularized by A3 > 0?
#
# Energy (2D thin film, dimensionless, lengths in units of R0, A = 1):
#   E[m] = w_ex int |grad m|^2 + w_fr int (lap m)^2
#          + w_a3 int |grad lap m|^2 - w_K int mz^2 - w_Z int mz
#          + w_dip (1/8pi) int int sigma(r) sigma(r')/|r-r'|
#   sigma = -div m,  w = (1, -0.3, A3, 1, 0.3, 1),  A3 = s*A2^2/A = 0.09 s.
#   s >= 1/4 bounded below; 1/4 <= s < 1/3 soft-mode window; s >= 1/3 monotonic.
#
# Working point (no fit involved):
#   J_zz(d) = [E_pair(+pi/2, +pi/2; d) - E_pair(+pi/2, -pi/2; d)] / 2
# with both cores (the points mz = -1) pinned at (-d/2, 0) and (+d/2, 0).
#
# Discretization: periodic FFT energy for the three gradient channels, using
# the positive fourth-order lattice-Laplacian symbol lambda and lambda^p for
# p=1,2,3. The dipole channel retains the finite-difference divergence and
# periodic FFT convolution. The A3 term is therefore a bounded, explicit
# lattice regularization, not the old open-boundary L^2 stencil.
#
# Minimizer: Riemannian L-BFGS on the unit spheres (FFT preconditioner built
# from the same lambda polynomial), then projected Newton-CG polish. The
# energy is quadratic in m, so Hessian*vector is one gradient call.
#
# Usage (ASCII output only):
#   python relax_a3_arbitration.py selftest
#   python relax_a3_arbitration.py single --s 0.28 [--init p1 --scale 1.0]
#   python relax_a3_arbitration.py pair   --s 0.28 --d 4 --hel same|opp [--init single|rigid]
#   python relax_a3_arbitration.py semirigid --s 0.28
#   python relax_a3_arbitration.py batch --stage 1|2 [--procs 12]
#   python relax_a3_arbitration.py report

import argparse
import glob
import json
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True

import numpy as np

W_EX, W_A2, W_K, W_Z, W_DIP = 1.0, -0.3, 1.0, 0.3, 1.0
S_LIST = [0.25, 0.28, 0.30, 0.32, 1.0 / 3.0, 0.40]
S_TAG = {0.25: "0.2500", 0.28: "0.2800", 0.30: "0.3000", 0.32: "0.3200", 1.0 / 3.0: "0.3333", 0.40: "0.4000"}
D_LIST = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
RIGID_C_REC = {2.0: 3.380540, 3.0: -1.584235, 4.0: -1.060551, 5.0: -0.478413, 6.0: -0.217433, 8.0: -0.054737}
# recorded table = skyrmion_theta_coeffs.two_body_grid at its default Nth = 560 (reproduced to 1e-6).
# It is Nth-limited (error ~ 1/Nth): 1.0-7.2% low in magnitude for d = 3..8, signs right.
RIGID_C = {2.0: 3.427328, 3.0: -1.601108, 4.0: -1.079410, 5.0: -0.490735, 6.0: -0.225501, 8.0: -0.059011}
# converged rigid C(d): Cartesian 1024^2, h = 0.1, box +-51.2 (h-converged to 1e-4); the polar pipeline
# extrapolated in Nth agrees to 2.4e-4 absolute.
DELTA_P1 = 2.9966
TOL_DELTA = 0.015          # pre-registered anchors (relative), set before the first run
TOL_ANCHOR = 0.003
CH_NAMES = ("ex", "fr", "a3", "K", "Z", "dip")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DEFAULT = os.path.join(HERE, "relax_a3_out")


def a3_of_s(s):
    return s * W_A2 * W_A2


def weights(s):
    return np.array([W_EX, W_A2, a3_of_s(s), W_K, W_Z, W_DIP])


def stag(s):
    return S_TAG.get(s if s in S_TAG else round(s, 4), "%.4f" % s)


# ------------------------------------------------------------------ stencils
def _dx(a, h):
    return (-a[..., 2:-2, 4:] + 8.0 * a[..., 2:-2, 3:-1] - 8.0 * a[..., 2:-2, 1:-3]
            + a[..., 2:-2, :-4]) / (12.0 * h)


def _dy(a, h):
    return (-a[..., 4:, 2:-2] + 8.0 * a[..., 3:-1, 2:-2] - 8.0 * a[..., 1:-3, 2:-2]
            + a[..., :-4, 2:-2]) / (12.0 * h)


def _lap(a, h2):
    c = a[..., 2:-2, 2:-2]
    nx = (-a[..., 2:-2, 4:] + 16.0 * a[..., 2:-2, 3:-1] - 30.0 * c
          + 16.0 * a[..., 2:-2, 1:-3] - a[..., 2:-2, :-4])
    ny = (-a[..., 4:, 2:-2] + 16.0 * a[..., 3:-1, 2:-2] - 30.0 * c
          + 16.0 * a[..., 1:-3, 2:-2] - a[..., :-4, 2:-2])
    return (nx + ny) / (12.0 * h2)


def _embed(g, n):
    """g centred in an n x n zero array (both sizes differ by an even number of cells)."""
    k = g.shape[-1]
    pad = (n - k) // 2
    assert n - k == 2 * pad
    f = np.zeros(g.shape[:-2] + (n, n))
    f[..., pad:pad + k, pad:pad + k] = g
    return f


def _dxT(g, n, h):
    """Transpose of Dx: (n-4)^2 -> n^2  (= -Dx of g centred in an (n+4)^2 zero frame)."""
    f = _embed(g, n + 4)
    return (f[..., 2:-2, 4:] - 8.0 * f[..., 2:-2, 3:-1] + 8.0 * f[..., 2:-2, 1:-3]
            - f[..., 2:-2, :-4]) / (12.0 * h)


def _dyT(g, n, h):
    f = _embed(g, n + 4)
    return (f[..., 4:, 2:-2] - 8.0 * f[..., 3:-1, 2:-2] + 8.0 * f[..., 1:-3, 2:-2]
            - f[..., :-4, 2:-2]) / (12.0 * h)


def _lapT(g, n, h2):
    return _lap(_embed(g, n + 4), h2)


# ------------------------------------------------------------------ grid
class Grid:
    def __init__(self, n=256, h=0.1):
        self.n, self.h, self.h2 = n, h, h * h
        self.ic = n // 2
        x = (np.arange(n) - n // 2) * h
        self.X = np.ascontiguousarray(np.broadcast_to(x[None, :], (n, n)))
        self.Y = np.ascontiguousarray(np.broadcast_to(x[:, None], (n, n)))
        k = 2.0 * np.pi * np.fft.fftfreq(n, d=h)
        kr = 2.0 * np.pi * np.fft.rfftfreq(n, d=h)
        self.K2 = k[:, None] ** 2 + k[None, :] ** 2
        self.K2r = k[:, None] ** 2 + kr[None, :] ** 2
        p = np.arange(n)
        off = np.where(p < n // 2, p, p - n) * h
        rr = np.hypot(off[:, None], off[None, :])
        rr[0, 0] = 1.0
        ker = 1.0 / rr
        ker[0, 0] = 3.5254944 / h          # cell average of 1/r (same constant as the A4 audit)
        self.KHAT = np.fft.rfft2(ker)

    def precond(self, w):
        lam = exchange_symbol(self)[:, :self.n // 2 + 1]
        p = lam * (w[0] + lam * (w[1] + w[2] * lam))
        return 1.0 / (2.0 * self.h2 * (p + w[3] + 0.5 * w[4]) + 1e-3)

    def conv(self, sf):
        return np.fft.irfft2(np.fft.rfft2(sf) * self.KHAT, s=(self.n, self.n))


class Pins:
    """Core pins: the listed grid nodes are held at m = -zhat."""

    def __init__(self, G, centers):
        self.ij = []
        self.mask = np.zeros((G.n, G.n), dtype=bool)
        for cx, cy in centers:
            i = int(G.ic + round(cy / G.h))
            j = int(G.ic + round(cx / G.h))
            assert abs((j - G.ic) * G.h - cx) < 1e-9 * max(1.0, abs(cx)) + 1e-12
            self.ij.append((i, j))
            self.mask[i, j] = True

    def apply(self, m):
        for i, j in self.ij:
            m[:, i, j] = (0.0, 0.0, -1.0)


# ------------------------------------------------------------------ energy / gradient
def exchange_symbol(G):
    """Symbol of the positive fourth-order periodic lattice Laplacian."""
    q = np.sin(np.pi * np.fft.fftfreq(G.n)) ** 2
    l = (4.0 / G.h2) * q * (1.0 + q / 3.0)
    return l[:, None] + l[None, :]


def channel_energies(m, G):
    h, h2, n = G.h, G.h2, G.n
    dx, dy = _dx(m, h), _dy(m, h)
    lam = exchange_symbol(G)
    power = np.sum(np.abs(np.fft.fft2(m, axes=(-2, -1))) ** 2, axis=0)
    ex = h2 / n**2 * np.array([np.sum(power * lam**p) for p in (1, 2, 3)])
    sf = _embed(-(dx[0] + dy[1]), n)
    conv = G.conv(sf)
    return np.array([*ex, -h2 * float(np.sum(m[2] * m[2])),
                     -h2 * float(np.sum(m[2])),
                     h2 * h2 / (8.0 * np.pi) * float(np.sum(sf * conv))])


def gradient(m, w, G):
    h, h2, n = G.h, G.h2, G.n
    lam = exchange_symbol(G)
    p = lam * (w[0] + lam * (w[1] + lam * w[2]))
    g = 2.0 * h2 * np.fft.ifft2(p * np.fft.fft2(m, axes=(-2, -1)), axes=(-2, -1)).real
    dx, dy = _dx(m, h), _dy(m, h)
    g[2] += h2 * (-2.0 * w[3] * m[2] - w[4])
    if w[5] != 0.0:
        conv = G.conv(_embed(-(dx[0] + dy[1]), n))
        phi = (h2 / (4.0 * np.pi)) * conv[2:-2, 2:-2]
        # channel_energies stores h^4 * sum(sigma * conv) / (8 pi),
        # so its derivative with respect to m carries one additional h^2
        # beyond the h^2 already included in phi.
        g[0] -= h2 * w[5] * _dxT(phi, n, h)
        g[1] -= h2 * w[5] * _dyT(phi, n, h)
    return g


def hess_vec(v, w, G, gbar):
    """(Hessian - diag(gbar)) v restricted to the tangent space; H is constant (E is quadratic)."""
    hv = gradient(v, w, G)
    hv[2] += G.h2 * w[4]
    return hv - gbar * v


def topological_Q(m, G):
    dx, dy = _dx(m, G.h), _dy(m, G.h)
    return float(np.sum(m[:, 2:-2, 2:-2] * np.cross(dx, dy, axis=0)) * G.h2 / (4.0 * np.pi))


# ------------------------------------------------------------------ minimizer
def minimize(m, w, G, pins=None, maxiter=6000, gtol=1e-10, mem=20, log=None, polish=True,
             g_switch=1e-5):
    n = G.n
    Pm = G.precond(w)
    mask = None if pins is None else pins.mask

    def tang(v, x):
        v = v - np.sum(v * x, axis=0) * x
        if mask is not None:
            v[:, mask] = 0.0
        return v

    def prec(v):
        return np.fft.irfft2(np.fft.rfft2(v, axes=(-2, -1)) * Pm, s=(n, n), axes=(-2, -1))

    def retract(x, a, d):
        y = x + a * d
        y /= np.sqrt(np.sum(y * y, axis=0))
        if pins is not None:
            pins.apply(y)
        return y

    def armijo(x, E, slope, d):
        a = 1.0
        for _ in range(45):
            xn = retract(x, a, d)
            ch = channel_energies(xn, G)
            En = float(w @ ch)
            if np.isfinite(En) and En <= E + 1e-4 * a * slope:
                return xn, En, ch, a
            a *= 0.5
        return None

    x = m / np.sqrt(np.sum(m * m, axis=0))
    if pins is not None:
        pins.apply(x)
    ch = channel_energies(x, G)
    E = float(w @ ch)
    g = gradient(x, w, G)
    gt = tang(g, x)
    gmax = float(np.abs(gt).max())
    t0 = time.time()
    it = 0
    status = "maxiter"

    # ---- phase 1: L-BFGS
    if gmax > g_switch:
        S, Y, rho = [], [], []
        a_prev = 1.0
        stall = 0
        status = "switch"
        for it in range(1, maxiter + 1):
            if gmax <= g_switch:
                break
            q = gt
            al = []
            for s, y, r in zip(reversed(S), reversed(Y), reversed(rho)):
                a = r * float(np.sum(s * q))
                al.append(a)
                q = q - a * y
            th = 1.0
            if S:
                py = prec(Y[-1])
                den = float(np.sum(Y[-1] * py))
                th = float(np.sum(S[-1] * Y[-1])) / den if den > 0 else 1.0
            r = th * prec(q)
            for (s, y, r0), a in zip(zip(S, Y, rho), reversed(al)):
                b = r0 * float(np.sum(y * r))
                r = r + s * (a - b)
            d = -tang(r, x)
            slope = float(np.sum(gt * d))
            if not np.isfinite(slope) or slope >= 0.0:
                S, Y, rho = [], [], []
                d = -tang(prec(gt), x)
                slope = float(np.sum(gt * d))
            got = armijo(x, E, slope, d)
            if got is None:
                status = "linesearch"
                break
            xn, En, chn, a = got
            gn = gradient(xn, w, G)
            gtn = tang(gn, xn)
            s = tang(xn - x, xn)
            y = gtn - tang(g, xn)
            sy = float(np.sum(s * y))
            if sy > 1e-10 * np.sqrt(float(np.sum(s * s)) * float(np.sum(y * y))):
                S.append(s)
                Y.append(y)
                rho.append(1.0 / sy)
                if len(S) > mem:
                    S.pop(0)
                    Y.pop(0)
                    rho.pop(0)
            dE = E - En
            x, E, ch, g, gt, gmax = xn, En, chn, gn, gtn, float(np.abs(gtn).max())
            a_prev = a if a < 1.0 else 0.5
            stall = stall + 1 if dE < 1e-12 else 0
            if log and it % 500 == 0:
                log("    lbfgs it=%5d E=%.10f |g|max=%.2e Q=%+.6f [%.0fs]"
                    % (it, E, gmax, topological_Q(x, G), time.time() - t0))
            if stall >= 5:
                status = "etol"
                break

    # ---- phase 2: projected Newton-CG polish
    nit = 0
    if polish and gmax > gtol:
        status = "maxiter"
        for k in range(40):
            gbar = np.sum(x * g, axis=0)
            r = -gt
            z = tang(prec(r), x)
            p = z
            rz = float(np.sum(r * z))
            res0 = np.sqrt(float(np.sum(r * r)))
            target = max(1e-3 * res0, 1e-14)
            dlt = np.zeros_like(x)
            ncg = 0
            res_prev = np.inf
            bad = 0
            for j in range(300):
                hp = tang(hess_vec(p, w, G, gbar), x)
                php = float(np.sum(p * hp))
                if php <= 1e-13 * float(np.sum(p * p)) * (float(np.sum(gt * gt)) + 1e-30) / max(res0 ** 2, 1e-300):
                    break
                al = rz / php
                dlt += al * p
                r -= al * hp
                ncg += 1
                res = np.sqrt(float(np.sum(r * r)))
                if res <= target:
                    break
                z = tang(prec(r), x)
                rzn = float(np.sum(r * z))
                if rzn <= 0.0:
                    break
                p = z + (rzn / rz) * p
                rz = rzn
                bad = bad + 1 if res > 0.99 * res_prev else 0
                res_prev = res
                if bad >= 5:
                    break
            slope = float(np.sum(gt * dlt))
            got = armijo(x, E, slope, dlt) if slope < 0 else None
            if got is None:
                status = status if status != "maxiter" else "newton_stop"
                break
            xn, En, chn, a = got
            gn = gradient(xn, w, G)
            gtn = tang(gn, xn)
            dE = E - En
            x, E, ch, g, gt, gmax = xn, En, chn, gn, gtn, float(np.abs(gtn).max())
            nit = k + 1
            if log:
                log("    newton %2d E=%.10f |g|max=%.2e cg=%d a=%.3g [%.0fs]"
                    % (nit, E, gmax, ncg, a, time.time() - t0))
            if gmax <= gtol:
                status = "gtol"
                break
            if dE < 1e-13:
                status = "etol"
                break
    elif gmax <= gtol:
        status = "gtol"
    return x, E, ch, gmax, status, it, nit, time.time() - t0


# ------------------------------------------------------------------ textures / diagnostics
def skyrmion_field(G, cx, cy, phi, prof="p1", scale=1.0):
    dx, dy = G.X - cx, G.Y - cy
    r = np.hypot(dx, dy)
    rho = r / scale
    if prof == "p1":
        th = np.pi / (1.0 + rho * rho)
    elif prof == "p2":
        th = np.pi * np.exp(-rho * rho)
    elif prof == "bp":
        th = np.arccos(np.clip((rho * rho - 1.0) / (rho * rho + 1.0), -1.0, 1.0))
    else:
        raise ValueError(prof)
    core = r < 1e-12
    th = np.where(core, np.pi, th)
    psi = np.arctan2(dy, dx) + phi
    return np.stack([np.sin(th) * np.cos(psi), np.sin(th) * np.sin(psi), np.cos(th)])


def pair_fields(ms, G, d, hel):
    """Two copies of the relaxed single field ms (helicity +pi/2, centred on the grid node ic, ic)."""
    shift = int(round(d / (2.0 * G.h)))
    assert abs(2.0 * shift * G.h - d) < 1e-9
    m1 = np.roll(ms, -shift, axis=2)
    m2 = np.roll(ms, shift, axis=2)
    if hel == "opp":
        idx = (2 * G.ic - np.arange(G.n)) % G.n
        m2 = m2[:, idx, :].copy()
        m2[1] *= -1.0
    return m1, m2, shift


def helicity_mean(m, G, cx, cy, r0, r1):
    r = np.hypot(G.X - cx, G.Y - cy)
    st = np.hypot(m[0], m[1])
    sel = (r >= r0) & (r <= r1) & (st > 0.2)
    if not sel.any():
        return float("nan"), 0.0
    psi = np.arctan2(m[1], m[0]) - np.arctan2(G.Y - cy, G.X - cx)
    wgt = st[sel]
    c = float(np.sum(wgt * np.cos(psi[sel])))
    s = float(np.sum(wgt * np.sin(psi[sel])))
    return float(np.arctan2(s, c)), float(np.hypot(c, s) / np.sum(wgt))


def radial_mz(m, G, cx, cy, rmax=10.0, db=0.05):
    r = np.hypot(G.X - cx, G.Y - cy)
    sel = r < rmax
    nb = int(rmax / db)
    idx = np.minimum((r[sel] / db).astype(int), nb - 1)
    cnt = np.bincount(idx, minlength=nb)
    prof = np.bincount(idx, weights=m[2][sel], minlength=nb) / np.maximum(cnt, 1)
    return (np.arange(nb) + 0.5) * db, prof


def radius_mz0(m, G, cx, cy):
    """Radius where the azimuthally averaged mz first crosses zero (= R0 for the profile P1)."""
    rc, prof = radial_mz(m, G, cx, cy)
    k = np.where(prof > 0.0)[0]
    if len(k) == 0 or k[0] == 0:
        return float("nan")
    j = k[0]
    p0, p1 = prof[j - 1], prof[j]
    return float(rc[j - 1] + (rc[j] - rc[j - 1]) * (-p0) / (p1 - p0))


def charge_density(m, G):
    dx, dy = _dx(m, G.h), _dy(m, G.h)
    return np.sum(m[:, 2:-2, 2:-2] * np.cross(dx, dy, axis=0), axis=0) * G.h2 / (4.0 * np.pi)


def centroid(m, G, half):
    q = charge_density(m, G)
    X = G.X[2:-2, 2:-2]
    Y = G.Y[2:-2, 2:-2]
    sel = np.ones_like(q, dtype=bool) if half == "all" else (X < 0.0 if half == "L" else (X > 0.0))
    s = float(np.sum(q[sel]))
    return float(np.sum(q[sel] * X[sel]) / s), float(np.sum(q[sel] * Y[sel]) / s)


def dispersion_info(s):
    """e(k) = k^2 + A2 k^4 + A3 k^6, A = 1.  de/dk = 0 at k^2 = (|A2| -+ sqrt(A2^2 - 3 A3 A)) / (3 A3)."""
    a3 = a3_of_s(s)
    out = dict(e_min=0.0, k_min=0.0, lam_min=float("inf"), k_max=float("nan"), lam_max=float("nan"),
               lam_zero=float("nan"))
    disc = W_A2 * W_A2 - 3.0 * a3 * W_EX
    if disc > 0.0:                                     # 1/4 <= s < 1/3: local max and local min at k > 0
        kmax = np.sqrt((abs(W_A2) + np.sqrt(disc)) / (3.0 * a3))
        kmin = np.sqrt((abs(W_A2) - np.sqrt(disc)) / (3.0 * a3))
        out.update(k_max=float(kmax), lam_max=float(2.0 * np.pi / kmax), k_min=float(kmin),
                   lam_min=float(2.0 * np.pi / kmin),
                   e_min=float(kmin ** 2 + W_A2 * kmin ** 4 + a3 * kmin ** 6))
    disc4 = W_A2 * W_A2 - 4.0 * a3 * W_EX
    if disc4 >= 0.0:                                   # s <= 1/4: e touches/crosses zero at k > 0
        kz = np.sqrt((abs(W_A2) + np.sqrt(disc4)) / (2.0 * a3))
        out["lam_zero"] = float(2.0 * np.pi / kz)
    return out


def fm_stability(G, s):
    """min over discrete modes of the Hessian symbol for in-plane fluctuations about +zhat."""
    w = weights(s)
    lam = exchange_symbol(G)
    sym = lam * (w[0] + lam * (w[1] + w[2] * lam)) + w[3] + 0.5 * w[4]
    return float(sym.min())


# ------------------------------------------------------------------ records
def save_record(out, name, rec, field):
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, name + ".npz"), m=field.astype(np.float32))
    rec["file"] = name + ".npz"
    with open(os.path.join(out, name + ".json"), "w", encoding="ascii") as f:
        json.dump(rec, f, indent=1)


def load_single(out, s):
    path = os.path.join(out, "single_s%s_p1" % stag(s) + ".json")
    with open(path, "r", encoding="ascii") as f:
        rec = json.load(f)
    m = np.load(os.path.join(out, rec["file"]))["m"].astype(np.float64)
    return rec, m


# ------------------------------------------------------------------ commands
def cmd_single(args):
    G = Grid(args.n, args.h)
    w = weights(args.s)
    pins = Pins(G, [(0.0, 0.0)])
    m0 = skyrmion_field(G, 0.0, 0.0, np.pi / 2, args.init, args.scale)
    ch0 = channel_energies(m0, G)
    E0 = float(w @ ch0)
    log = (lambda s: print(s, flush=True)) if not args.quiet else None
    x, E, ch, gmax, status, it, nit, sec = minimize(m0, w, G, pins, log=log)
    r0 = radius_mz0(x, G, 0.0, 0.0)
    hel = [helicity_mean(x, G, 0.0, 0.0, 0.5 * r0 * f, 0.5 * r0 * f + 0.15)[0] for f in (0.6, 1.6, 3.0)]
    rc, prof = radial_mz(x, G, 0.0, 0.0)
    tail = [float(prof[int(round(r / 0.05)) - 1]) for r in (2.0, 3.0, 4.0, 6.0, 8.0)]
    rec = dict(kind="single", s=args.s, a3=a3_of_s(args.s), init=args.init, scale=args.scale, n=args.n, h=args.h,
               E=E, E_init=E0, ch=dict(zip(CH_NAMES, [float(c) for c in ch])), Q=topological_Q(x, G),
               R_star=r0, helicity=hel, tail_mz=tail, gmax=gmax, status=status, it_lbfgs=it, it_newton=nit,
               seconds=sec, disp=dispersion_info(args.s))
    name = "single_s%s_%s" % (stag(args.s), args.init) + ("" if abs(args.scale - 1.0) < 1e-12 else "_sc%.3g" % args.scale)
    save_record(args.out, name, rec, x)
    print("SINGLE s=%.4f A3=%.6f init=%s x%.3g  E=%.9f  Q=%+.6f  R*=%.6f  hel=%+.4f %+.4f %+.4f" %
          (args.s, a3_of_s(args.s), args.init, args.scale, E, rec["Q"], r0, hel[0], hel[1], hel[2]))
    print("  ch ex=%.6f fr=%.6f a3=%.6f K=%.6f Z=%.6f dip=%.6f  gmax=%.2e status=%s lbfgs=%d newton=%d %.0fs" %
          (ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], gmax, status, it, nit, sec))
    print("  <mz> at rho=2,3,4,6,8: " + " ".join("%+.3e" % t for t in tail))
    return 0 if (status in ("gtol", "etol") or gmax < 1e-8) else 2


def cmd_pair(args):
    G = Grid(args.n, args.h)
    w = weights(args.s)
    rec_s, ms = load_single(args.out, args.s) if args.init == "single" else (None, None)
    if args.init == "single":
        m1, m2, shift = pair_fields(ms, G, args.d, args.hel)
    else:
        m1 = skyrmion_field(G, -args.d / 2, 0.0, np.pi / 2, "p1")
        m2 = skyrmion_field(G, args.d / 2, 0.0, np.pi / 2 if args.hel == "same" else -np.pi / 2, "p1")
        shift = int(round(args.d / (2.0 * G.h)))
    pins = Pins(G, [(-args.d / 2, 0.0), (args.d / 2, 0.0)])
    m0 = m1 + m2
    m0[2] -= 1.0
    ch0 = channel_energies(m0, G)
    E0 = float(w @ ch0)
    log = (lambda s: print(s, flush=True)) if not args.quiet else None
    x, E, ch, gmax, status, it, nit, sec = minimize(m0, w, G, pins, log=log)
    c = args.d / 2.0
    rl = radius_mz0(x, G, -c, 0.0)
    rr = radius_mz0(x, G, c, 0.0)
    hel = [helicity_mean(x, G, -c, 0.0, 0.5, max(rl, 0.3) + 0.4), helicity_mean(x, G, c, 0.0, 0.5, max(rr, 0.3) + 0.4)]
    cL, cR = centroid(x, G, "L"), centroid(x, G, "R")
    Q = topological_Q(x, G)
    rec = dict(kind="pair", s=args.s, a3=a3_of_s(args.s), d=args.d, hel=args.hel, init=args.init, n=args.n, h=args.h,
               E=E, E_init=E0, ch=dict(zip(CH_NAMES, [float(v) for v in ch])), Q=Q,
               helicity=[h[0] for h in hel], hel_order=[h[1] for h in hel],
               R=[rl, rr], centroid=[cL, cR], d_eff=float(cR[0] - cL[0]),
               E_single=(rec_s["E"] if rec_s else float("nan")),
               E_bkg=float(-w[3] * G.h2 * G.n * G.n - w[4] * G.h2 * G.n * G.n),
               gmax=gmax, status=status, it_lbfgs=it, it_newton=nit, seconds=sec)
    name = "pair_s%s_d%.1f_%s_%s" % (stag(args.s), args.d, args.hel, args.init)
    save_record(args.out, name, rec, x)
    eint = E - 2.0 * rec["E_single"] + rec["E_bkg"]
    print("PAIR s=%.4f d=%.1f %s init=%s  E=%.9f  E_int=%.6f  Q=%+.6f  hel=%+.4f,%+.4f  R=%.4f,%.4f  d_eff=%.4f" %
          (args.s, args.d, args.hel, args.init, E, eint, Q, hel[0][0], hel[1][0], rl, rr, rec["d_eff"]))
    print("  gmax=%.2e status=%s lbfgs=%d newton=%d %.0fs" % (gmax, status, it, nit, sec))
    return 0 if (status in ("gtol", "etol") or gmax < 1e-8) else 2


def cmd_semirigid(args):
    """Rigid unnormalized superposition of the RELAXED single profile (profile effect only)."""
    G = Grid(args.n, args.h)
    w = weights(args.s)
    rec_s, ms = load_single(args.out, args.s)
    zh = np.zeros((3, G.n, G.n))
    zh[2] = 1.0
    ch_bkg = channel_energies(zh, G)
    ch_single = np.array([rec_s["ch"][k] for k in CH_NAMES])
    tab = {}
    for d in args.ds:
        vals = []
        for hel in ("same", "opp"):
            m1, m2, _ = pair_fields(ms, G, d, hel)
            ch = channel_energies(m1 + m2 - zh, G)
            vals.append(w * (ch - 2.0 * ch_single + ch_bkg))
        tab["%.1f" % d] = dict(E_int=dict(zip(CH_NAMES, ((vals[0] + vals[1]) / 2.0).tolist())),
                               J_zz=dict(zip(CH_NAMES, ((vals[0] - vals[1]) / 2.0).tolist())))
    rec = dict(kind="semirigid", s=args.s, a3=a3_of_s(args.s), R_star=rec_s["R_star"], table=tab)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "semirigid_s%s.json" % stag(args.s)), "w", encoding="ascii") as f:
        json.dump(rec, f, indent=1)
    for d, row in tab.items():
        print("SEMI s=%.4f d=%s  J_zz=%.6f  (ex %.4f fr %.4f a3 %.4f)" %
              (args.s, d, sum(row["J_zz"].values()), row["J_zz"]["ex"], row["J_zz"]["fr"], row["J_zz"]["a3"]))
    return 0


def cmd_batch(args):
    s_list = [args.s] if args.s is not None else S_LIST
    jobs = []
    if args.stage == 1:
        for s in s_list:
            for init, sc in (("p1", 1.0), ("p1", 0.7), ("p1", 1.4), ("bp", 1.0)):
                jobs.append(("single_s%s_%s%s" % (stag(s), init, "" if sc == 1.0 else "_sc%.3g" % sc),
                             ["single", "--s", repr(s), "--init", init, "--scale", repr(sc)]))
            jobs.append(("semirigid_s%s" % stag(s), ["semirigid", "--s", repr(s)]))
    else:
        for s in s_list:
            for d in args.ds:
                for hel in ("same", "opp"):
                    jobs.append(("pair_s%s_d%.1f_%s_single" % (stag(s), d, hel),
                                 ["pair", "--s", repr(s), "--d", repr(d), "--hel", hel, "--init", "single"]))
            for d in args.extra_ds:
                for hel in ("same", "opp"):
                    jobs.append(("pair_s%s_d%.1f_%s_rigid" % (stag(s), d, hel),
                                 ["pair", "--s", repr(s), "--d", repr(d), "--hel", hel, "--init", "rigid"]))
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    pending = list(jobs)
    running = []
    failed = []
    done = 0
    t0 = time.time()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="ascii")
    while pending or running:
        while pending and len(running) < args.procs:
            name, a = pending.pop(0)
            fh = open(os.path.join(args.out, "logs", name + ".log"), "w", encoding="ascii")
            # Global options must precede the subcommand; placing --h after
            # `pair` is ambiguous with pair's --help/--hel options.
            cmd = [sys.executable, "-I", os.path.abspath(__file__), "--out", args.out,
                   "--n", str(args.n), "--h", str(args.h)] + a
            p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                 cwd=args.out, env=env)
            fh.close()
            running.append((name, p))
        time.sleep(1.0)
        for item in list(running):
            name, p = item
            rc = p.poll()
            if rc is not None:
                running.remove(item)
                done += 1
                if rc != 0:
                    failed.append((name, rc))
                print("[%3d/%3d] %-34s rc=%d  %.0fs" % (done, len(jobs), name, rc, time.time() - t0), flush=True)
    print("batch done: %d jobs, %d failed, %.0fs" % (len(jobs), len(failed), time.time() - t0))
    for name, rc in failed:
        print("  FAILED %s rc=%d" % (name, rc))
    return 0 if not failed else 1


def _pair_converged(pair):
    """Same criterion the pair commands use for the exit code (cmd_pair / cmd_single)."""
    return pair.get("status") in ("gtol", "etol") or (
        isinstance(pair.get("gmax"), (int, float)) and pair["gmax"] < 1e-8
    )


def _relaxed_jzz_cell(same, opp):
    """Only compare two relaxed pairs in the two-skyrmion sector.

    Order of checks: missing -> "--"; either branch not converged -> "not_converged";
    either branch not in the two-skyrmion sector (|Q + 2| > 0.05) -> "excluded".
    """
    if same is None or opp is None:
        return "--"
    for pair in (same, opp):
        q = pair.get("Q")
        if not (isinstance(q, (int, float)) and abs(q + 2.0) <= 0.05):
            return "excluded"
    for pair in (same, opp):
        if not _pair_converged(pair):
            return "not_converged"
    return "%.6f" % ((same["E"] - opp["E"]) / 2.0)


def cmd_report(args):
    recs = {}
    for f in sorted(glob.glob(os.path.join(args.out, "*.json"))):
        with open(f, "r", encoding="ascii") as fh:
            r = json.load(fh)
        recs[os.path.basename(f)[:-5]] = r
    singles = {k: v for k, v in recs.items() if v.get("kind") == "single"}
    pairs = {k: v for k, v in recs.items() if v.get("kind") == "pair"}
    semi = {k: v for k, v in recs.items() if v.get("kind") == "semirigid"}
    print("=" * 100)
    print("A3 relaxation arbitration: relaxed J_zz(d) at the working point (phi1, phi2) = (+pi/2, +-/pi/2), cores pinned")
    print("=" * 100)
    print("1. single skyrmion (physical weights, A2 = -0.3 + A3)")
    print("  %-6s %-9s %-9s %-8s %-7s %-15s %-10s %-9s %-8s %-7s %-5s" %
          ("s", "A3", "E", "Q", "R*", "ch ex/fr/a3/K/dip", "init", "gmax", "hel(1.6R*)", "status", "rc"))
    for k in sorted(singles):
        r = singles[k]
        c = r["ch"]
        print("  %-6.4f %-9.6f %-9.4f %-+8.5f %-7.4f %7.3f/%7.3f/%7.2f/%8.2f/%6.3f %-10s %-9.1e %+-8.4f %-7s %s" %
              (r["s"], r["a3"], r["E"], r["Q"], r["R_star"], c["ex"], c["fr"], c["a3"], c["K"], c["dip"],
               k.split("_", 2)[2], r["gmax"], r["helicity"][1], r["status"], ""))
    print()
    print("2. J_zz(d) = [E(++) - E(+-)]/2   rigid P1 = converged C(d)")
    print("   Relaxed pairs require |Q + 2| <= 0.05 and convergence on both branches")
    print("   (excluded = outside the two-skyrmion sector; not_converged = status not gtol/etol and gmax >= 1e-8; -- = missing).")
    ds = sorted({round(v["d"], 3) for v in pairs.values()} | set(D_LIST))
    hdr = "  %-5s %-11s" % ("d", "rigid P1") + "".join("%-13s" % ("s=%.4f" % s) for s in S_LIST)
    print(hdr)
    for d in ds:
        row = "  %-5.1f %-11s" % (d, ("%.6f" % RIGID_C[d]) if d in RIGID_C else "--")
        for s in S_LIST:
            a = pairs.get("pair_s%s_d%.1f_same_single" % (stag(s), d))
            b = pairs.get("pair_s%s_d%.1f_opp_single" % (stag(s), d))
            row += "%-13s" % _relaxed_jzz_cell(a, b)
        print(row)
    print()
    print("   semi-rigid (relaxed profile, unnormalized superposition):")
    print(hdr)
    for d in ds:
        row = "  %-5.1f %-11s" % (d, ("%.6f" % RIGID_C[d]) if d in RIGID_C else "--")
        for s in S_LIST:
            r = semi.get("semirigid_s%s" % stag(s))
            t = r["table"].get("%.1f" % d) if r else None
            row += "%-13s" % (("%.6f" % sum(t["J_zz"].values())) if t else "--")
        print(row)
    return 0


def cmd_selftest_periodic(args):
    """Fast checks for the periodic spectral regularization actually in use."""
    t0 = time.time()
    G = Grid(64, 0.1)
    rng = np.random.default_rng(20261226)
    fails = 0

    def check(name, value, tol):
        nonlocal fails
        ok = np.isfinite(value) and abs(value) <= tol
        fails += 0 if ok else 1
        print("  %-58s %11.3e (tol %.0e) %s" %
              (name, value, tol, "PASS" if ok else "FAIL"))

    print("[1] periodic lambda symbol versus constant/Nyquist energy")
    w = weights(0.28)
    z = np.zeros((3, G.n, G.n))
    z[2] = 1.0
    base = channel_energies(z, G)
    q = np.arange(G.n)
    for name, mode, ij in (("constant", np.ones((G.n, G.n)), (0, 0)),
                           ("Nyquist-x", np.broadcast_to((-1.0) ** q, (G.n, G.n)), (0, G.n // 2)),
                           ("Nyquist-xy", (-1.0) ** (q[:, None] + q[None, :]), (G.n // 2, G.n // 2))):
        amp = 1e-4
        m = z.copy()
        m[0] = amp * mode
        m[2] = np.sqrt(1.0 - m[0] * m[0])
        measured = float(w @ (channel_energies(m, G) - base) / (G.h2 * np.sum(m[0] * m[0])))
        lam = exchange_symbol(G)[ij]
        expected = lam * (w[0] + lam * (w[1] + lam * w[2])) + w[3] + 0.5 * w[4]
        check("%s energy coefficient" % name, measured / expected - 1.0, 1e-6)

    print("[2] weighted gradient finite difference and Hessian-vector")
    m = rng.normal(size=(3, G.n, G.n))
    v = rng.normal(size=m.shape)
    eps = 1e-5
    fd = float(w @ (channel_energies(m + eps * v, G) - channel_energies(m - eps * v, G))) / (2.0 * eps)
    gd = float(np.sum(gradient(m, w, G) * v))
    check("directional FD - gradient", (fd - gd) / max(abs(fd), 1e-12), 1e-7)
    hv = hess_vec(v, w, G, np.zeros((G.n, G.n)))
    gp = gradient(m + eps * v, w, G)
    gm = gradient(m - eps * v, w, G)
    hrel = float(np.max(np.abs((gp - gm) / (2.0 * eps) - hv)) / np.max(np.abs(hv)))
    check("Hessian-vector relative error", hrel, 1e-7)

    print("[3] discrete ferromagnetic stability")
    for s in S_LIST:
        val = fm_stability(G, s)
        ok = np.isfinite(val) and val > 0.0
        fails += 0 if ok else 1
        print("  s=%.4f min symbol=%+.6e %s" % (s, val, "PASS" if ok else "FAIL"))

    print("[4] 64^2 minimizer smoke test")
    pins = Pins(G, [(0.0, 0.0)])
    x, E, ch, gmax, status, it, nit, sec = minimize(
        skyrmion_field(G, 0.0, 0.0, np.pi / 2, "p1"), w, G, pins)
    ok = status in ("gtol", "etol") or gmax < 1e-8
    fails += 0 if ok else 1
    print("  status=%s E=%.9f Q=%+.6f |g|max=%.2e %.1fs %s" %
          (status, E, topological_Q(x, G), gmax, sec, "PASS" if ok else "FAIL"))
    print("SELFTEST PERIODIC %s (%d FAIL, %.1fs)" %
          ("PASS" if fails == 0 else "FAIL", fails, time.time() - t0))
    return 0 if fails == 0 else 1


def cmd_selftest(args):
    t0 = time.time()
    G = Grid(256, 0.1)
    n, h, h2 = G.n, G.h, G.h2
    fails = 0
    rng = np.random.default_rng(20261212)

    def report(name, val, tol, unit=""):
        nonlocal fails
        ok = np.isfinite(val) and abs(val) <= tol
        fails += 0 if ok else 1
        print("  %-62s %11.3e  (tol %.0e)  %s" % (name, val, tol, "PASS" if ok else "FAIL"))

    print("[1] adjointness of the stencils on a 256^2 grid (relative)")
    a = rng.standard_normal((3, n, n))
    for nm, fwd, adj, nout in (("Dx", _dx, _dxT, n), ("Dy", _dy, _dyT, n), ("L", _lap, _lapT, n)):
        g = rng.standard_normal(fwd(a, h).shape) if nm != "L" else rng.standard_normal(_lap(a, h2).shape)
        lhs = float(np.sum(fwd(a, h if nm != "L" else h2) * g))
        rhs = float(np.sum(a * adj(g, nout, h if nm != "L" else h2)))
        report("<%s a, g> - <a, DxT g>  [%s]" % (nm, nm), (lhs - rhs) / abs(lhs), 1e-12)
    g2 = rng.standard_normal((3, n - 8, n - 8))
    lhs = float(np.sum(_lap(_lap(a, h2), h2) * g2))
    rhs = float(np.sum(_lap(a, h2) * _lapT(g2, n - 4, h2)))
    report("<LL a, g> - <L a, LT g>", (lhs - rhs) / abs(lhs), 1e-12)

    print("[2] gradient vs finite differences, all six channels (s in the sweep)")
    base = skyrmion_field(G, 0.31, -0.22, np.pi / 2, "p1")
    noise = np.zeros((3, n, n))
    for c in range(3):
        for _ in range(6):
            kx, ky = rng.integers(1, 9, size=2)
            ph = rng.uniform(0, 2 * np.pi)
            noise[c] += 0.05 * np.cos(kx * G.X + ky * G.Y + ph)
    fld = base + noise
    fld /= np.sqrt(np.sum(fld * fld, axis=0))
    for s in S_LIST:
        w = weights(s)
        g = gradient(fld, w, G)
        worst = 0.0
        for _ in range(24):
            c = int(rng.integers(0, 3))
            i, j = int(rng.integers(60, n - 60)), int(rng.integers(60, n - 60))
            eps = 1e-5
            fp = fld.copy()
            fp[c, i, j] += eps
            fm = fld.copy()
            fm[c, i, j] -= eps
            fd = float(w @ channel_energies(fp, G) - w @ channel_energies(fm, G)) / (2 * eps)
            worst = max(worst, abs(fd - g[c, i, j]) / max(abs(fd), 1e-3))
        report("s=%.4f  max rel |FD - gradient|" % s, worst, 1e-6)

    print("[3] Hessian-vector product vs finite difference of the gradient")
    v = rng.standard_normal((3, n, n)) * 0.3 * np.exp(-(G.X ** 2 + G.Y ** 2) / 9.0)
    gbar = np.zeros((n, n))
    hv = hess_vec(v, weights(0.30), G, gbar)
    gp = gradient(fld + 1e-4 * v, weights(0.30), G)
    gm = gradient(fld - 1e-4 * v, weights(0.30), G)
    report("max |(g+ - g-)/(2e) - Hv| / max|Hv|", float(np.max(np.abs((gp - gm) / 2e-4 - hv)) / np.max(np.abs(hv))), 1e-6)

    print("[4] dispersion e(k) = k^2 + A2 k^4 + A3 k^6 and stability of the ferromagnetic background")
    for s in S_LIST:
        info = dispersion_info(s)
        val = fm_stability(G, s)
        ok = np.isfinite(val) and val > 0.0
        fails += 0 if ok else 1
        if np.isfinite(info["lam_max"]):
            txt = "local max at lambda=%.4f, local min at lambda=%.4f, e_min=%+.5f" % (info["lam_max"], info["lam_min"], info["e_min"])
        else:
            txt = "monotonic"
        if np.isfinite(info["lam_zero"]):
            txt += ", zero at lambda=%.4f" % info["lam_zero"]
        print("  s=%.4f A3=%.6f  %-74s  min discrete symbol %.6f  %s" %
              (s, a3_of_s(s), txt, val, "PASS" if ok else "FAIL"))

    print("[5] gold anchors: rigid unnormalized P1 superposition at A2/A = -0.3")
    w0 = weights(S_LIST[0]) * np.array([1, 1, 0, 1, 1, 1])
    wc = weights(S_LIST[0]) * np.array([1, 1, 0, 0, 0, 0])   # ex + fr only: C(d) = 2[K + (A2/A) F1fr]
    delta = float("nan")
    for nn in (256, 384, 512):
        GG = Grid(nn, 0.1)
        zh = np.zeros((3, nn, nn))
        zh[2] = 1.0
        delta = float(w0 @ (channel_energies(skyrmion_field(GG, 0.0, 0.0, 0.0, "p1"), GG)
                           - channel_energies(skyrmion_field(GG, 0.0, 0.0, np.pi / 2, "p1"), GG)))
        print("      delta = E(Neel) - E(Bloch): n=%d box=+-%.1f  %.6f   (recorded, Hankel: %.6f)" % (nn, nn * 0.05, delta, DELTA_P1))
    report("delta (n=512) / delta_recorded - 1", delta / DELTA_P1 - 1.0, TOL_DELTA)
    for nn, tag, check in ((256, "production grid 256^2, box +-12.8: the algebraic P1 tail is cut (box effect, no pass/fail)", False),
                           (768, "box +-38.4", True)):
        GG = Grid(nn, 0.1)
        zh = np.zeros((3, nn, nn))
        zh[2] = 1.0
        print("      %s" % tag)
        for d in D_LIST:
            p1 = skyrmion_field(GG, -d / 2, 0.0, np.pi / 2, "p1")
            a = channel_energies(p1 + skyrmion_field(GG, d / 2, 0.0, np.pi / 2, "p1") - zh, GG)
            b = channel_energies(p1 + skyrmion_field(GG, d / 2, 0.0, -np.pi / 2, "p1") - zh, GG)
            c = float(wc @ (a - b)) / 2.0
            print("      d=%.1f  rigid J_zz = [E(++) - E(+-)]/2 = %.6f   converged %.6f   recorded table %.6f (%+.2f%%)" %
                  (d, c, RIGID_C[d], RIGID_C_REC[d], 100.0 * (RIGID_C_REC[d] / RIGID_C[d] - 1.0)))
            if check:
                report("d=%.1f  rigid J_zz / converged - 1" % d, c / RIGID_C[d] - 1.0, TOL_ANCHOR)
        del GG, zh, a, b, p1

    print("[6] minimizer regression at the September demo weights (1, +0.3, 0, 1, 0.3, 1), BP init")
    w_old = np.array([1.0, 0.3, 0.0, 1.0, 0.3, 1.0])
    pins = Pins(G, [(0.0, 0.0)])
    x, E, ch, gmax, status, it, nit, sec = minimize(skyrmion_field(G, 0.0, 0.0, np.pi / 2, "bp"), w_old, G, pins)
    q = topological_Q(x, G)
    print("      E=%.9f  Q=%+.6f  |g|max=%.2e  status=%s  lbfgs=%d newton=%d  %.0fs" % (E, q, gmax, status, it, nit, sec))
    print("      ch ex=%.4f fr=%.4f K=%.4f Z=%.4f dip=%.6f   (September log at 4000 steps: E=-788.5606, Q=-0.9999, |g|max=6.7e-3,"
          " ex=28.43 fr=58.27 K=-641.76 Z=-642.39 dip=0.0000)" % (ch[0], ch[1], ch[3], ch[4], ch[5]))
    report("September value - new E  (must be > 0: the new minimizer goes lower)", -788.5606 - E, -1e-6)
    report("|Q + 1|", abs(q + 1.0), 1e-5)
    report("gmax", gmax, 1e-8)
    report("dip of a Bloch skyrmion (exact zero)", abs(ch[5]), 1e-9)
    x2, E2, _, gmax2, st2, it2, nit2, _ = minimize(skyrmion_field(G, 0.0, 0.0, np.pi / 2, "p1", 1.3), w_old, G, pins)
    print("      second start (P1 x1.3): E=%.9f  |g|max=%.2e status=%s lbfgs=%d newton=%d" % (E2, gmax2, st2, it2, nit2))
    report("|E(start 2) - E(start 1)|", abs(E2 - E), 1e-8)

    print("[7] regression of the energy against relax_skyrmion.channel_energies (same field, 4th-order D^2 vs L: expect ~1e-4)")
    try:
        sys.path.insert(0, HERE)
        import relax_skyrmion as rs
        fldb = skyrmion_field(G, 0.0, 0.0, np.pi / 2, "p1")
        old = rs.channel_energies(fldb)
        new = channel_energies(fldb, G)
        names = ("ex", "fr", "K", "Z", "dip")
        for i, nm in enumerate(names):
            j = i if i < 2 else i + 1
            print("      %-3s old=%+.8f new=%+.8f rel=%+.2e" % (nm, old[i], new[j], new[j] / old[i] - 1.0))
        report("max |new/old - 1| over ex, fr, K, Z", max(abs(new[j] / old[i] - 1.0) for i, j in ((0, 0), (1, 1), (2, 3), (3, 4))), 1e-3)
    except Exception as exc:      # the old module is optional for the arbitration itself
        print("      skipped: %s" % exc)

    print("SELFTEST %s  (%d FAIL, %.0fs)" % ("PASS" if fails == 0 else "FAIL", fails, time.time() - t0))
    return 0 if fails == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--h", type=float, default=0.1)
    ap.add_argument("--quiet", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("selftest-periodic")
    p = sub.add_parser("single")
    p.add_argument("--s", type=float, required=True)
    p.add_argument("--init", default="p1", choices=["p1", "p2", "bp"])
    p.add_argument("--scale", type=float, default=1.0)
    p = sub.add_parser("pair")
    p.add_argument("--s", type=float, required=True)
    p.add_argument("--d", type=float, required=True)
    p.add_argument("--hel", choices=["same", "opp"], required=True)
    p.add_argument("--init", choices=["single", "rigid"], default="single")
    p = sub.add_parser("semirigid")
    p.add_argument("--s", type=float, required=True)
    p.add_argument("--ds", type=float, nargs="+", default=D_LIST)
    p = sub.add_parser("batch")
    p.add_argument("--stage", type=int, choices=[1, 2], required=True)
    p.add_argument("--procs", type=int, default=12)
    p.add_argument("--s", type=float, default=None, help="run one s value instead of the full S_LIST")
    p.add_argument("--ds", type=float, nargs="+", default=D_LIST)
    p.add_argument("--extra-ds", type=float, nargs="+", default=[])
    sub.add_parser("report")
    args = ap.parse_args()
    return {"selftest": cmd_selftest, "selftest-periodic": cmd_selftest_periodic,
            "single": cmd_single, "pair": cmd_pair, "semirigid": cmd_semirigid,
            "batch": cmd_batch, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

"""Relaxed axisymmetric Bloch skyrmion of the thesis functional: the 1D radial problem.

Functional, units E0 = Aex t, lengths in R0, w_ex = 1:
    E = 2 pi int_0^inf [ th'^2 + sin^2 th / rho^2 + w_fr |lap m|^2 + w_K sin^2 th + w_Z (1 - cos th)] rho drho
    m = (sin th cos(phi + pi/2), sin th sin(phi + pi/2), cos th)
    |lap m|^2 = [ lap m_z ]^2 + [ lap m_phi - m_phi / rho^2 ]^2,   lap f = f'' + f'/rho
    th'^2 + sin^2 th / rho^2 = (d m_z / drho)^2 + (d m_phi / drho)^2 + (m_phi / rho)^2
The thesis dipole term is identically zero for this texture (div m = 0), so this is the full thesis
functional restricted to the axisymmetric Bloch sector.

Method: theta on rho_i = i h, i = 0..n; first derivative D and radial Laplacian
L = (1/rho) d/drho (rho d/drho) as sparse matrices in conservative form on half nodes (regularity at
the axis built in); trapezoid rule in rho.  Every term is m^T Q m with m = m_z or m_phi, so the exact
gradient and Hessian-vector products follow from Q (float64).  Newton conjugate gradient.

Usage
    python monomer_radial_1d.py            self-checks, then the profile at the working point
    python monomer_radial_1d.py 0.3 1 0.3  optional: w_fr w_K w_Z
Output: monomer_radial_1d_profile.txt (rho in R0, theta), written in the current directory.
"""
import sys

import numpy as np
import scipy.optimize as so
import scipy.sparse as sp

WEIGHTS = (0.3, 1.0, 0.3)            # (w_fr, w_K, w_Z) at the working point, A2 = +0.3
PROFILE = 'monomer_radial_1d_profile.txt'


def operators(n, h):
    """rho, D, L, and the 1 / rho, 1 / rho^2 factors (zero on the axis, by regularity)."""
    rho = np.arange(n + 1) * h
    i = np.arange(1, n)
    rows = np.concatenate([i, i])
    cols = np.concatenate([i - 1, i + 1])
    vals = np.concatenate([-0.5 / h * np.ones(i.size), 0.5 / h * np.ones(i.size)])
    dmat = sp.csr_matrix((vals, (rows, cols)), shape=(n + 1, n + 1))
    rh = rho + 0.5 * h                                        # rho_{i+1/2}
    rows = np.concatenate([i, i, i, [0, 0]])
    cols = np.concatenate([i - 1, i, i + 1, [0, 1]])
    vals = np.concatenate([rh[i - 1] / (rho[i] * h * h), -(rh[i] + rh[i - 1]) / (rho[i] * h * h),
                          rh[i] / (rho[i] * h * h), [-4.0 / h ** 2, 4.0 / h ** 2]])
    lmat = sp.csr_matrix((vals, (rows, cols)), shape=(n + 1, n + 1))
    ir = np.zeros(n + 1)
    ir[1:] = 1.0 / rho[1:]
    wq = h * rho
    wq[-1] *= 0.5
    return rho, dmat.tocsr(), lmat.tocsr(), ir, ir * ir, wq


class Radial:
    def __init__(self, n, h, weights=WEIGHTS):
        self.rho, self.d, self.l, self.ir, self.ir2, self.wq = operators(n, h)
        self.dt, self.lt = self.d.T.tocsr(), self.l.T.tocsr()
        self.weights = weights

    def qz(self, x):
        """Q_z x: the mz quadratic form, w_fr L^T W L + D^T W D"""
        w = self.wq
        return self.weights[0] * self.lt @ (w * (self.l @ x)) + self.dt @ (w * (self.d @ x))

    def qf(self, x):
        """Q_f x: the m_phi quadratic form, w_fr (L - R2)^T W (L - R2) + D^T W D + R W R + w_K W"""
        w = self.wq
        lx = self.l @ x - self.ir2 * x
        return (self.weights[0] * (self.lt @ (w * lx) - self.ir2 * (w * lx)) + self.dt @ (w * (self.d @ x))
                + self.ir * (w * (self.ir * x)) + self.weights[1] * w * x)

    def energy(self, theta, grad=False, parts_out=False):
        w, (w_fr, w_k, w_z) = self.wq, self.weights
        sz, sf = np.cos(theta), np.sin(theta)
        a = self.l @ sz
        b = self.l @ sf - self.ir2 * sf
        cz, cf, d = self.d @ sz, self.d @ sf, self.ir * sf
        parts = (np.sum(w * (cz * cz + cf * cf + d * d)), np.sum(w * (a * a + b * b)),
                 np.sum(w * sf * sf), np.sum(w * (1.0 - sz)))
        e = 2.0 * np.pi * (parts[0] + w_fr * parts[1] + w_k * parts[2] + w_z * parts[3])
        if grad:
            g = 2.0 * np.pi * (-2.0 * sf * self.qz(sz) + 2.0 * sz * self.qf(sf) + w_z * w * sf)
            return (g, e, parts) if parts_out else (g, e)
        return (e, parts) if parts_out else e

    def hessp(self, theta, v):
        w, w_z = self.wq, self.weights[2]
        sz, sf = np.cos(theta), np.sin(theta)
        mz, mf = -sf, sz                                        # dm_z / dtheta, dm_phi / dtheta
        return 2.0 * np.pi * (2.0 * (mz * self.qz(mz * v) - sz * self.qz(sz) * v)
                              + 2.0 * (mf * self.qf(mf * v) - sf * self.qf(sf) * v) + w_z * w * sz * v)


def relax(rd, theta0):
    """Minimum of the 1D functional from the start theta0."""
    res = so.minimize(lambda x: rd.energy(x), theta0, jac=lambda x: rd.energy(x, grad=True)[0],
                      hessp=rd.hessp, method='trust-ncg', options={'gtol': 1e-11, 'maxiter': 20000})
    return res.x, res


def character(rd, theta):
    rho = rd.rho
    e, parts = rd.energy(theta, parts_out=True)
    w_fr, w_k, w_z = rd.weights
    ch = {'E_ex': 2 * np.pi * parts[0], 'E_fr': 2 * np.pi * w_fr * parts[1], 'E_K': 2 * np.pi * w_k * parts[2],
          'E_Z': 2 * np.pi * w_z * parts[3], 'E': e, 'theta0': theta[0], 'thetaL': theta[-1],
          'gmax': float(np.max(np.abs(rd.energy(theta, grad=True)[0])))}
    ch['R_A'] = np.sqrt(2.0 * np.sum(rd.wq * (1.0 - np.cos(theta))))
    k = int(np.argmax(theta < 0.5 * np.pi))
    a, b = theta[k - 1] - 0.5 * np.pi, theta[k] - 0.5 * np.pi
    ch['R_half'] = rho[k - 1] + a / (a - b) * (rho[k] - rho[k - 1])
    lhs, rhs = 2.0 * ch['E_fr'], 2.0 * (ch['E_K'] + ch['E_Z'])
    ch['virial'] = (lhs - rhs) / (abs(lhs) + abs(rhs))
    return ch


def p1(rd, r):
    return np.pi / (1.0 + (rd.rho / r) ** 2)


def line(tag, ch):
    print("      %-14s E %10.6f   ex %8.4f  fr %8.4f  K %8.4f  Z %8.4f   R_half %8.5f  R_A %8.5f  theta(0) %.6f"
          "  |g|max %.1e  virial %+.1e" % (tag, ch['E'], ch['E_ex'], ch['E_fr'], ch['E_K'], ch['E_Z'], ch['R_half'],
                                           ch['R_A'], ch['theta0'], ch['gmax'], ch['virial']))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    weights = tuple(float(a) for a in sys.argv[1:4]) if len(sys.argv) >= 4 else WEIGHTS
    print("=" * 112)
    print("  relaxed axisymmetric Bloch skyrmion, thesis functional, 1D radial  (w_fr, w_K, w_Z) = %s" % (weights,))
    print("=" * 112)

    # ---- self-checks on a coarse grid ----
    rd = Radial(200, 0.05, weights)
    rho = rd.rho
    f = 1.0 + rho ** 2 + rho ** 4 / 16.0
    err_l = np.max(np.abs(rd.l @ f - (4.0 + rho ** 2))[1:-1])
    err_d = np.max(np.abs(rd.d @ rho ** 2 - 2.0 * rho)[1:-1])
    err_0 = abs((rd.l @ f)[0] - 4.0)
    print()
    print("  [S1] operators, h = 0.05: max|L f - (4 + rho^2)| on interior nodes = %.1e (truncation 3 h^2 / 8 = %.1e),"
          " at the axis %.1e (h^2 / 4 = %.1e), last node %.1e ; max|D rho^2 - 2 rho| = %.1e"
          % (err_l, 3 * 0.05 ** 2 / 8, err_0, 0.05 ** 2 / 4, (rd.l @ f)[-1] - (4.0 + rho[-1] ** 2), err_d))
    print("       ->  %s" % ("PASS" if err_l < 1.1 * 3 * 0.05 ** 2 / 8 and err_d < 1e-9 else "FAIL"))
    th = p1(rd, 1.1) + 0.05 * np.sin(3.0 * rho) * np.exp(-rho)
    g = rd.energy(th, grad=True)[0]
    worst = 0.0
    for i in (0, 1, 2, 5, 17, 60, 130, 199, 200):
        dth = np.zeros_like(th)
        dth[i] = 1e-6
        fd = (rd.energy(th + dth) - rd.energy(th - dth)) / 2e-6
        worst = max(worst, abs(fd - g[i]) / max(abs(g[i]), 1.0))
    rng = np.random.default_rng(1)
    v = rng.standard_normal(th.size)
    hv = rd.hessp(th, v)
    fd_h = (rd.energy(th + 1e-6 * v, grad=True)[0] - rd.energy(th - 1e-6 * v, grad=True)[0]) / 2e-6
    err_h = np.max(np.abs(hv - fd_h)) / np.max(np.abs(hv))
    print("  [S2] gradient vs central differences at 9 nodes: worst relative deviation %.1e ; Hessian-vector product"
          " vs central difference of the gradient along a random vector: relative deviation %.1e"
          % (worst, err_h))
    print("       ->  %s" % ("PASS" if worst < 1e-6 and err_h < 1e-6 else "FAIL"))
    print("  [S3] P1 profile of radius R0 on the 1D functional (continuum: E_ex / 2 pi = 4.5087,"
          " E_fr / 2 pi / w_fr = 18.862 from the 2026-12-12 numpy reference):")
    for nn, hh in ((1000, 0.04), (2000, 0.02), (4000, 0.01), (8000, 0.005)):
        rd = Radial(nn, hh, weights)
        _, parts = rd.energy(p1(rd, 1.0), parts_out=True)
        print("       h = %-6g rho_max %3g : E_ex / 2 pi = %.5f   E_fr / 2 pi / w_fr = %.5f" % (hh, rd.rho[-1], parts[0], parts[1]))
    fine = (parts[0] / 4.5087 - 1.0, parts[1] / 18.862 - 1.0)         # the finest grid
    print("       finest grid minus continuum: %+.1e, %+.1e  ->  %s"
          % (fine + ("PASS" if min(fine) > -3e-3 and max(fine) < 3e-3 else "FAIL",)))
    rd = Radial(4000, 0.01, weights)
    _, parts = rd.energy(p1(rd, 1.0), parts_out=True)
    print("  [S4] scaling of each channel of the P1 profile under theta(rho) -> theta(lambda rho), lambda = 1.1:"
          " ex %.4f  fr %.4f  K %.4f  Z %.4f  (expected 1, 1.21, 0.826, 0.826)"
          % tuple(c / b for c, b in zip(rd.energy(p1(rd, 1.0 / 1.1), parts_out=True)[1], parts)))

    # ---- the working point ----
    print()
    print("  [M] minimum of the 1D functional, three starts (P1 of radius 0.8 / 1.1 / 1.6 R0), rho_max = 20 R0:")
    results, nit = {}, []
    for n, h in ((500, 0.04), (1000, 0.02), (2000, 0.01)):
        rd = Radial(n, h, weights)
        for r0 in (0.8, 1.1, 1.6):
            th, res = relax(rd, p1(rd, r0))
            ch = character(rd, th)
            line("h %.2f R0 %.1f" % (h, r0), ch)
            results[(h, r0)] = th
            nit.append(res.nit)
    print("       Newton iterations %s, all converged: %s" % (nit, "yes" if max(nit) < 20000 else "NO"))
    print()
    print("  [M] domain check at h = 0.02, start radius 1.1:")
    for n in (750, 1000, 1500):
        rd = Radial(n, 0.02, weights)
        th, _ = relax(rd, p1(rd, 1.1))
        line("rho_max %4.0f" % rd.rho[-1], character(rd, th))

    # ---- final profile and its own checks ----
    rd = Radial(2000, 0.01, weights)
    th, res = relax(rd, results[(0.01, 1.1)])
    ch = character(rd, th)
    rho = rd.rho
    print()
    print("  [P] profile at h = 0.01 (refined from the h = 0.01 solution):")
    line("final", ch)
    e0 = ch['E']
    sc = []
    for lam in (0.9, 0.95, 1.05, 1.1):
        thl = np.interp(rho * lam, rho, th, right=0.0)       # theta(lambda rho)
        sc.append(rd.energy(thl) - e0)
    print("       E(theta(lambda rho)) - E(min) for lambda = 0.9, 0.95, 1.05, 1.1 (interpolated): %s  (all >= 0"
          " expected)" % "  ".join("%+.3e" % s for s in sc))
    # linear tail: (-B + w_fr B^2 + (w_K + w_Z/2)) th = 0, B th = beta th, th = Re[C K_1(k rho)], k = sqrt(beta)
    k_tail = np.sqrt((1.0 + 1j * np.sqrt(max(4.0 * weights[0] * (weights[1] + weights[2] / 2.0) - 1.0, 0.0)))
                     / (2.0 * weights[0]))
    print("       Q = (cos th(0) - cos th(inf)) / 2 = %.6f ; tail: th(5) %+.2e  th(8) %+.2e  th(10) %+.2e  th(15) %+.2e"
          "  (linear theory: Re[C K_1(k rho)], k = %.6f %+.6fi, decay length %.4f R0, node spacing %.4f R0)" % (
              0.5 * (np.cos(th[0]) - np.cos(th[-1])), th[500], th[800], th[1000], th[1500],
              k_tail.real, k_tail.imag, 1.0 / k_tail.real, np.pi / k_tail.imag))
    print()
    print("      %-8s %-12s %-12s %-12s" % ("rho", "theta", "mz = cos", "sin(theta)"))
    for r in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0,
              3.5, 4.0, 5.0, 6.0, 8.0, 10.0):
        i = int(round(r / 0.01))
        print("      %-8.2f %-12.7f %-12.7f %-12.7f" % (r, th[i], np.cos(th[i]), np.sin(th[i])))
    with open(PROFILE, 'w', encoding='utf-8') as fp:
        fp.write("# theta(rho) of the relaxed axisymmetric Bloch skyrmion, thesis functional"
                 " (w_ex, w_fr, w_K, w_Z) = (1, %g, %g, %g)\n# rho in units of R0, uniform grid h = 0.01,"
                 " rho_max = %g\n# E_ex %.7f  E_fr %.7f  E_K %.7f  E_Z %.7f  E %.7f  R_half %.7f  R_A %.7f"
                 " (units E0 = Aex t, R0)\n" % (weights + (rho[-1], ch['E_ex'], ch['E_fr'], ch['E_K'], ch['E_Z'],
                                                             ch['E'], ch['R_half'], ch['R_A'])))
        for i in range(th.size):
            fp.write("%.7g %.12g\n" % (rho[i], th[i]))
    print()
    print("  profile written to " + PROFILE)
    return 0


if __name__ == '__main__':
    sys.exit(main())

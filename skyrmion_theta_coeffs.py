#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
skyrmion_theta_coeffs.py  (v2)
==============================
Coefficient derivation for the DMI-free frustrated-magnet TWO-skyrmion
energy functional, for two Theta(rho) profile ansatze (the "T5 gate"):

    P1 (Lorentzian / algebraic) :  Theta = pi / (1 + rho^2)     tail ~ pi/rho^2
    P2 (Gaussian)               :  Theta = pi * exp(-rho^2)     tail ~ exp(-rho^2)

Both: Theta(0)=pi, Theta(inf)=0  (core m_z=-1, background m_z=+1), Q=-1.

Formalism (memory/skyrmion/helicity-potential-problem-set.md):
  m   = (sin Th cos(th+phi), sin Th sin(th+phi), cos Th)
  S   = Th' cos Th + sin Th / rho
  div m = cos(phi) S ;  curl_z m = sin(phi) S
  lap m = A (cos(th+phi), sin(th+phi), 0) + B (0,0,1)
  A = Th''cosTh - Th'^2 sinTh + Th'cosTh/rho - sinTh/rho^2
  B = -Th''sinTh - Th'^2 cosTh - Th'sinTh/rho

IMPORTANT (background subtraction):  cos Th -> 1 at large rho, so the
anisotropy/Zeeman integrals are IR-divergent (~ system area).  Physical
(single-skyrmion) values are measured RELATIVE to the uniform background:
  I_K  = int (cos^2 Th - 1) rho drho = - int sin^2 Th rho drho   (finite)
  I_Z  = int (cos Th - 1) rho drho                               (finite)
  F0K(d) = int (cos Th1 - 1)(cos Th2 - 1) d2r                    (finite, ->0)
The exchange/frustration integrands already vanish at infinity (finite as-is).

ASCII-only output.  Dimensionless units (A, A2, K, mu0 Ms^2 factored out).
"""
import numpy as np
from scipy import integrate
from scipy.special import j0
import sympy as sp

RHO = sp.symbols('rho', positive=True)


# =====================================================================
# 1. SYMBOLIC
# =====================================================================
def symbolic_profiles():
    TH = {'P1_lorentz': sp.pi / (1 + RHO**2),
          'P2_gauss':   sp.pi * sp.exp(-RHO**2)}
    out = {}
    for name, th in TH.items():
        thp = sp.diff(th, RHO)
        thpp = sp.diff(thp, RHO)
        S = sp.simplify(thp * sp.cos(th) + sp.sin(th) / RHO)
        out[name] = dict(th=sp.simplify(th), thp=sp.simplify(thp),
                         thpp=sp.simplify(thpp), S=S)
    return out


def print_symbolic(sym):
    print("=" * 72)
    print("  SECTION 1  SYMBOLIC FORMS (sympy)")
    print("=" * 72)
    print("  A(rho) = Th''cosTh - Th'^2 sinTh + Th'cosTh/rho - sinTh/rho^2")
    print("  B(rho) = -Th''sinTh - Th'^2 cosTh - Th'sinTh/rho")
    print("  (A,B evaluated numerically from the stable Th,Th',Th'' below)")
    for name, d in sym.items():
        print("\n--- %s ---" % name)
        print("  Theta   = %s" % sp.sstr(d['th']))
        print("  Theta'  = %s" % sp.sstr(d['thp']))
        print("  Theta'' = %s" % sp.sstr(d['thpp']))
        print("  S(rho)  = %s" % sp.sstr(d['S']))
        print("  limits: S/rho -> %s (rho->0);  Theta*rho^2 -> %s (rho->oo)"
              % (sp.sstr(sp.limit(d['S'] / RHO, RHO, 0)),
                 sp.sstr(sp.limit(d['th'] * RHO**2, RHO, sp.oo))))


# =====================================================================
# 2. NUMERIC profile functions (stable)
# =====================================================================
def make_numeric(sym_one):
    return dict(th=sp.lambdify(RHO, sym_one['th'], 'numpy'),
                thp=sp.lambdify(RHO, sym_one['thp'], 'numpy'),
                thpp=sp.lambdify(RHO, sym_one['thpp'], 'numpy'))


def S_of(fn, r):
    """S = Th' cosTh + sinTh/rho, with an optional profile-specific axis limit."""
    r = np.asarray(r, float)
    custom = fn.get('S')
    if custom is not None:
        return np.asarray(custom(r), float)
    rs = np.where(r > 1e-12, r, 1e-12)
    Th = fn['th'](rs); Thp = fn['thp'](rs)
    S = Thp * np.cos(Th) + np.sin(Th) / rs
    return np.where(r > 1e-12, S, 0.0)


def AB_of(fn, r):
    """A,B from the defining formula, using stable Th,Th',Th'' (no overflow)."""
    r = np.asarray(r, float)
    custom = fn.get('AB')
    if custom is not None:
        A, B = custom(r)
        return np.asarray(A, float), np.asarray(B, float)
    rs = np.where(r > 1e-12, r, 1e-12)
    Th = fn['th'](rs); Thp = fn['thp'](rs); Thpp = fn['thpp'](rs)
    c, s = np.cos(Th), np.sin(Th)
    A = Thpp * c - Thp**2 * s + Thp * c / rs - s / rs**2
    B = -Thpp * s - Thp**2 * c - Thp * s / rs
    # rho->0 limits (both profiles share Th ~ pi - pi rho^2): A->3pi, B->0
    small = r <= 1e-12
    if np.any(small):
        A = np.where(small, 3 * np.pi, A)
        B = np.where(small, 0.0, B)
    return A, B


# =====================================================================
# 3. SINGLE-BODY 1D RADIAL INTEGRALS
# =====================================================================
def single_body(fn):
    th, thp = fn['th'], fn['thp']

    def f_ex(r):   # (Th'^2 + sin^2 Th/r^2) r
        if r <= 1e-12:
            return 0.0
        return thp(r)**2 * r + np.sin(th(r))**2 / r

    def f_fr(r):   # (A^2+B^2) r
        A, B = AB_of(fn, np.array([r]))
        return (A[0]**2 + B[0]**2) * r

    def f_K(r):    # (cos^2 Th - 1) r  = -sin^2 Th r   (background subtracted)
        return -np.sin(th(r))**2 * r

    def f_Z(r):    # (cos Th - 1) r                    (background subtracted)
        return (np.cos(th(r)) - 1.0) * r

    def f_Q(r):    # (1/2) Th' sin Th
        return 0.5 * thp(r) * np.sin(th(r))

    if fn.get('radial_grid') is not None:
        grid = np.asarray(fn['radial_grid'], float)
        if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0.0):
            raise ValueError('radial_grid must be a strictly increasing 1D array')
        funcs = [('I_ex', f_ex), ('I_fr', f_fr), ('I_K', f_K),
                 ('I_Z', f_Z), ('Q', f_Q)]
        res = {}
        for key, f in funcs:
            values = np.asarray([f(float(r)) for r in grid], float)
            res[key] = np.trapezoid(values, grid)
            res[key + '_err'] = np.nan
        return res

    lo, hi = 1e-7, 100.0
    res = {}
    for key, f in [('I_ex', f_ex), ('I_fr', f_fr), ('I_K', f_K),
                   ('I_Z', f_Z), ('Q', f_Q)]:
        val, err = integrate.quad(f, lo, hi, limit=500, epsabs=1e-11,
                                  epsrel=1e-11)
        res[key] = val; res[key + '_err'] = err
    return res


# =====================================================================
# 4. HANKEL machinery (dipole + K cross-check)
# =====================================================================
# S~(k) = 2 pi int_0^inf S(rho) J0(k rho) rho drho
# int int f(r)f(r')/|r-r'| d2r d2r' = int_0^inf |f~(k)|^2 dk          (validated)
# delta = (1/8pi) G(0);  D(d) = (1/4pi) G(d);  G(d)=int_0^inf S~^2 J0(kd) dk
# autocorrelation:  K(d) = (1/2pi) int_0^inf k S~(k)^2 J0(kd) dk

def hankel_S(fS, kgrid, rmax=100.0, nr=8000):
    r = np.linspace(1e-6, rmax, nr)
    Sr = fS(r)
    out = np.empty_like(kgrid)
    for i, k in enumerate(kgrid):
        out[i] = 2 * np.pi * np.trapezoid(Sr * j0(k * r) * r, r)
    return out


def dipole_and_K(fS, dvals, kmax=80.0, nk=6000, rmax=100.0, nr=8000):
    kgrid = np.linspace(1e-6, kmax, nk)
    St = hankel_S(fS, kgrid, rmax=rmax, nr=nr)
    St2 = St**2
    G0 = np.trapezoid(St2, kgrid)
    delta = G0 / (8 * np.pi)
    D = np.array([np.trapezoid(St2 * j0(kgrid * d), kgrid) / (4 * np.pi)
                  for d in dvals])
    Kh = np.array([np.trapezoid(kgrid * St2 * j0(kgrid * d), kgrid) / (2 * np.pi)
                   for d in dvals])
    return delta, D, Kh


def validate_hankel():
    print("\n" + "=" * 72)
    print("  SECTION 4a  HANKEL VALIDATION (Gaussian analytic test)")
    print("=" * 72)
    f = lambda r: np.exp(-np.asarray(r, float)**2)
    kgrid = np.linspace(1e-6, 12, 2000)        # only where analytic is O(1)
    ft = hankel_S(f, kgrid, rmax=12.0, nr=6000)
    ft_an = np.pi * np.exp(-kgrid**2 / 4)
    mask = np.abs(ft_an) > 1e-4 * np.max(np.abs(ft_an))   # avoid div by ~0
    relerr = np.max(np.abs(ft[mask] - ft_an[mask]) / np.abs(ft_an[mask]))
    # integral over ALL k for the energy identity
    kfull = np.linspace(1e-6, 40, 6000)
    ftf = hankel_S(f, kfull, rmax=12.0, nr=6000)
    val = np.trapezoid(ftf**2, kfull)
    exact = np.pi**2 * np.sqrt(np.pi / 2)
    # NOTE (2026-10-24, verify_numerics_convergence.py C1): a pure RELATIVE
    # pointwise test is unachievable in the TAIL of S~, where |S~| ~ 3e-4 while
    # the trapezoid floor is ~2e-6 absolute => relerr ~ 7e-3 BY CONSTRUCTION.
    # That is a threshold artifact, not a convention error.  The identity used
    # downstream (SECTION 4b) is the integral one, so we judge on
    # (absolute error / peak) AND (integral relative error).
    absdev = np.abs(ft - ft_an)
    peak = np.max(np.abs(ft_an))
    absrel = np.max(absdev) / peak
    relint = abs(val - exact) / exact
    print("  max rel err S~(k) vs pi exp(-k^2/4) (k<12) : %.3e  [informational]"
          % relerr)
    print("  max |dS~| / max|S~|  (absolute)            : %.3e" % absrel)
    print("  int|f~|^2 dk numeric=%.8f exact=%.8f relerr=%.3e"
          % (val, exact, relint))
    ok = absrel < 1e-6 and relint < 1e-5
    print("  -> Hankel convention VALIDATED" if ok else "  -> CHECK FAILED")
    return ok


# =====================================================================
# 5. TWO-BODY GRID INTEGRALS
# =====================================================================
def two_body_grid(fn, d, Rmax=60.0, Nr=1600, Nth=560):
    r = np.linspace(1e-6, Rmax, Nr)
    theta = np.linspace(0, 2 * np.pi, Nth, endpoint=False)
    R, TH = np.meshgrid(r, theta, indexing='ij')
    X = R * np.cos(TH); Y = R * np.sin(TH)
    R2 = np.sqrt((X - d)**2 + Y**2)
    R2 = np.where(R2 < 1e-9, 1e-9, R2)
    TH2 = np.arctan2(Y, X - d)

    thf, thpf = fn['th'], fn['thp']
    T1 = thf(R); T1p = thpf(R); T2 = thf(R2); T2p = thpf(R2)
    S1 = S_of(fn, R); S2 = S_of(fn, R2)
    A1, B1 = AB_of(fn, R)
    A2v, B2v = AB_of(fn, R2)

    dot = np.divide(R - d * np.cos(TH), R2, out=np.ones_like(R2),
                    where=R2 > 1e-9)
    w = R

    def integ(F):
        # Periodic trapezoid on [0, 2*pi): include the wraparound interval.
        return np.trapezoid((2 * np.pi / Nth) * np.sum(F * w, axis=1), r)

    Kd = integ(S1 * S2)                                       # cos(dphi): ex in-plane
    F0ex = integ(np.sin(T1) * T1p * np.sin(T2) * T2p * dot)   # phi-blind: ex zz
    F1fr = integ(A1 * A2v * np.cos(TH - TH2))                 # cos(dphi): fr in-plane
    F0fr = integ(B1 * B2v)                                    # phi-blind: fr zz
    F0K = integ((np.cos(T1) - 1.0) * (np.cos(T2) - 1.0))      # phi-blind: aniso (bkg-sub)
    return dict(K=Kd, F0ex=F0ex, F1fr=F1fr, F0fr=F0fr, F0K=F0K)


def berry_inclusion(fn, d, dphi, Rmax=60.0, Nr=1600, Nth=560):
    r"""Berry inclusion-exclusion for the two-skyrmion superposition.

    Superposition m12 = m1 + m2 - zhat (skyrmion 2 at (d,0), skyrmion 1 at origin).
    Its polar angle satisfies  cosTheta12 = m12^z / |m12|, with

        m12^z    = cosT1 + cosT2 - 1                        (phi-independent)
        |m12|^2  = m12^z^2 + sin^2 T1 + sin^2 T2
                   + 2 sinT1 sinT2 cos(TH - TH2 + dphi)     (dphi = phi1 - phi2)

    Berry term  B[m] = int (1 - cosTheta) d^2r.  Inclusion-exclusion:

        B_int = B[m12] - B[m1] - B[m2] + B[zhat]            (B[zhat] = 0)
              = int (cosT1 + cosT2 - cosTheta12 - 1) R dR dTH

    written as ONE integrand so it vanishes pointwise as d -> oo (numerically clean).

    Returns:
        B_int (scalar)
    """
    r = np.linspace(1e-6, Rmax, Nr)
    theta = np.linspace(0, 2 * np.pi, Nth, endpoint=False)
    R, TH = np.meshgrid(r, theta, indexing='ij')
    X = R * np.cos(TH)
    Y = R * np.sin(TH)
    R2 = np.sqrt((X - d) ** 2 + Y ** 2)
    R2 = np.where(R2 < 1e-9, 1e-9, R2)
    TH2 = np.arctan2(Y, X - d)

    thf = fn['th']
    T1 = thf(R)
    T2 = thf(R2)

    mz = np.cos(T1) + np.cos(T2) - 1.0
    inpl2 = (np.sin(T1) ** 2 + np.sin(T2) ** 2
             + 2.0 * np.sin(T1) * np.sin(T2) * np.cos(TH - TH2 + dphi))
    norm = np.sqrt(mz * mz + inpl2)
    # |m12| -> 0 at isolated points: regularize cosTheta12 -> 1 (background zhat)
    c12 = np.divide(mz, norm, out=np.ones_like(norm), where=norm > 1e-9)

    w = R

    def integ(F):
        return np.trapezoid(np.trapezoid(F * w, theta, axis=1), r)

    return integ(np.cos(T1) + np.cos(T2) - c12 - 1.0)


def berry_connections(fn, d, dphi, Rmax=60.0, Nr=1600, Nth=560):
    r"""V17: Berry connections A_{phi1}, A_{phi2} and the monopole B[m12].

    A_{phi_i} = int (1-cos Theta12) (dPhi12/dphi_i) d2r
    B[m12]    = int (1-cos Theta12) d2r

    Identity (global helicity rotation):  A_{phi1} + A_{phi2} = B[m12].

    dPhi12/dphi1 = sinT1 (sinT1 + sinT2 cosD) / |m12_perp|^2
    dPhi12/dphi2 = sinT2 (sinT2 + sinT1 cosD) / |m12_perp|^2
    D = TH - TH2 + dphi ; |m12_perp|^2 = sin^2T1 + sin^2T2 + 2 sinT1 sinT2 cosD.

    Returns:
        dict(A1=..., A2=..., B12=...)
    """
    r = np.linspace(1e-6, Rmax, Nr)
    theta = np.linspace(0, 2 * np.pi, Nth, endpoint=False)
    R, TH = np.meshgrid(r, theta, indexing='ij')
    X = R * np.cos(TH)
    Y = R * np.sin(TH)
    R2 = np.sqrt((X - d) ** 2 + Y ** 2)
    R2 = np.where(R2 < 1e-9, 1e-9, R2)
    TH2 = np.arctan2(Y, X - d)
    thf = fn['th']
    T1 = thf(R)
    T2 = thf(R2)

    s1, s2 = np.sin(T1), np.sin(T2)
    cosD = np.cos(TH - TH2 + dphi)
    inpl2 = s1 ** 2 + s2 ** 2 + 2.0 * s1 * s2 * cosD
    mz = np.cos(T1) + np.cos(T2) - 1.0
    norm = np.sqrt(mz * mz + inpl2)
    c12 = np.divide(mz, norm, out=np.ones_like(norm), where=norm > 1e-9)
    one_minus_cos = 1.0 - c12

    # floor only where |m12_perp| ~ 0 (measure-zero background, one_minus_cos ~ 0)
    inpl2_safe = np.where(inpl2 > 1e-18, inpl2, 1e-18)
    dPhi1 = s1 * (s1 + s2 * cosD) / inpl2_safe
    dPhi2 = s2 * (s2 + s1 * cosD) / inpl2_safe

    w = R

    def integ(F):
        return np.trapezoid(np.trapezoid(F * w, theta, axis=1), r)

    A1 = integ(one_minus_cos * dPhi1)
    A2 = integ(one_minus_cos * dPhi2)
    B12 = integ(one_minus_cos)
    return dict(A1=A1, A2=A2, B12=B12)


def cartesian_exchange_check(fn, d, phi1, phi2, Lbox=25.0, n=1300):
    """Independent estimate of int grad m1 . grad m2 on a fine cartesian grid
    (np.gradient), to compare against F0ex + cos(dphi) K."""
    x = np.linspace(-Lbox, Lbox, n); y = np.linspace(-Lbox, Lbox, n)
    X, Y = np.meshgrid(x, y, indexing='ij')
    h = x[1] - x[0]
    th = fn['th']

    def mfield(Xc, Yc, phi):
        Rr = np.sqrt(Xc**2 + Yc**2)
        Tt = th(Rr)
        psi = np.arctan2(Yc, Xc) + phi
        return (np.sin(Tt) * np.cos(psi), np.sin(Tt) * np.sin(psi), np.cos(Tt))

    m1 = mfield(X, Y, phi1)
    m2 = mfield(X - d, Y, phi2)
    tot = 0.0
    for a in range(3):
        g1x = np.gradient(m1[a], h, axis=0); g1y = np.gradient(m1[a], h, axis=1)
        g2x = np.gradient(m2[a], h, axis=0); g2y = np.gradient(m2[a], h, axis=1)
        tot += g1x * g2x + g1y * g2y
    return np.trapezoid(np.trapezoid(tot, y, axis=1), x)


# =====================================================================
# 6. MAIN
# =====================================================================
def main():
    sym = symbolic_profiles()
    print_symbolic(sym)
    num = {k: make_numeric(v) for k, v in sym.items()}
    fns = {k: dict(th=v['th'], thp=v['thp'], thpp=v['thpp']) for k, v in num.items()}

    # ---- single body ----
    print("\n" + "=" * 72)
    print("  SECTION 3  SINGLE-BODY RADIAL INTEGRALS (background-subtracted)")
    print("=" * 72)
    print("  E_ex = 2 pi A I_ex ; E_fr = 2 pi A2 I_fr")
    print("  E_K  = -2 pi K I_K , I_K = int(cos^2Th-1)rho drho = -int sin^2Th rho drho")
    print("  E_Z  = -2 pi mu0HzMs I_Z , I_Z = int(cosTh-1)rho drho")
    print("  Q = (1/2) int Th' sinTh drho  (= -1, pure boundary term)")
    sb = {}
    for name, fn in fns.items():
        r = single_body(fn); sb[name] = r
        print("\n  --- %s ---" % name)
        print("    I_ex = %14.8f  (err %.1e)" % (r['I_ex'], r['I_ex_err']))
        print("    I_fr = %14.8f  (err %.1e)" % (r['I_fr'], r['I_fr_err']))
        print("    I_K  = %14.8f  (err %.1e)  [bkg-subtracted, finite]"
              % (r['I_K'], r['I_K_err']))
        print("    I_Z  = %14.8f  (err %.1e)  [bkg-subtracted, finite]"
              % (r['I_Z'], r['I_Z_err']))
        print("    Q    = %14.8f" % r['Q'])

    # ---- hankel validation ----
    validate_hankel()

    dvals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0])

    # ---- dipole + K(hankel) ----
    print("\n" + "=" * 72)
    print("  SECTION 4b  DIPOLE delta, D(d)  and  K(d) Hankel cross-check")
    print("=" * 72)
    dip = {}
    for name, fn in fns.items():
        delta, D, Kh = dipole_and_K(lambda r: S_of(fn, r), dvals)
        dip[name] = dict(delta=delta, D=D, Kh=Kh)
        print("\n  --- %s ---" % name)
        print("    delta_dimless = (1/8pi)G(0) = %.8f" % delta)

    # ---- two-body grid ----
    print("\n" + "=" * 72)
    print("  SECTION 5  TWO-BODY CROSS COEFFICIENTS (2D polar grid)")
    print("=" * 72)
    print("  E_ex^int = 2A [ F0ex(d) + cos(dphi) K(d) ]   (factor 2 = inclusion-exclusion)")
    print("  E_fr^int = 2A2[ F0fr(d) + cos(dphi) F1fr(d) ]")
    print("  E_K^int  = -2 K F0K(d)  (phi-blind, bkg-subtracted)")
    tb_all = {}
    for name, fn in fns.items():
        rows = [(d, two_body_grid(fn, d)) for d in dvals]
        tb_all[name] = rows
        print("\n  --- %s ---" % name)
        print("    %5s %13s %13s %13s %13s %13s %13s"
              % ("d", "K(grid)", "K(hankel)", "F0ex", "F1fr", "F0fr", "F0K"))
        for (d, tb), Kh in zip(rows, dip[name]['Kh']):
            print("    %5.1f %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f"
                  % (d, tb['K'], Kh, tb['F0ex'], tb['F1fr'], tb['F0fr'], tb['F0K']))

    # ---- K grid vs hankel agreement ----
    # CAVEAT (2026-10-24 FINAL; sections C3b/C3c/C3d of
    # verify_numerics_convergence.py):
    #   * the HANKEL value IS converged in dr, kmax and rmax (refining dr by
    #     32x, or kmax 80 -> 320, leaves it bit-identical); the old kmax=320
    #     row that seemed to "move 2x" was an ALIAS artifact of nr capping,
    #   * the GRID value is Rmax-converged but THETA-limited: at d=12, Nr
    #     doubling does nothing while Nth 560 -> 1120 halves the gap,
    #   * a pure relative test is meaningless once K(d) -> 0 (P2, d >= 5).
    # Hence report an ABSOLUTE scale too, and take large-d K(d) from the
    # Hankel transform (or a grid with Nth >~ 4480), not from the polar grid.
    print("\n  K(d) grid-vs-Hankel   rel=|Kg-Kh|/|Kh|   abs=|Kg-Kh|/max|K|")
    for name in fns:
        Kg = np.array([t[1]['K'] for t in tb_all[name]])
        Kh = dip[name]['Kh']
        scale = max(np.max(np.abs(Kg)), np.max(np.abs(Kh)), 1e-30)
        mrel = np.max(np.abs(Kg - Kh) / np.maximum(np.abs(Kh), 1e-12))
        mabs = np.max(np.abs(Kg - Kh)) / scale
        print("    %-12s rel=%.3e   abs=%.3e" % (name, mrel, mabs))

    # ---- Helmholtz / exchange cartesian check ----
    print("\n" + "=" * 72)
    print("  SECTION 6  EXCHANGE CHECK  int grad m1.grad m2 (cartesian, fine)")
    print("            vs  F0ex + cos(dphi) K   (grid)")
    print("=" * 72)
    for name, fn in fns.items():
        for d, p1, p2 in [(4.0, 0.0, 0.0), (4.0, 0.0, np.pi/2), (6.0, 0.3, 1.1)]:
            tb = two_body_grid(fn, d)
            analytic = tb['F0ex'] + np.cos(p1 - p2) * tb['K']
            direct = cartesian_exchange_check(fn, d, p1, p2)
            rel = abs(direct - analytic) / max(abs(analytic), 1e-9)
            print("  %s d=%.1f phi=(%.2f,%.2f): cart=%.6f grid=%.6f rel=%.2e"
                  % (name, d, p1, p2, direct, analytic, rel))

    # ---- assemble ----
    print("\n" + "=" * 72)
    print("  SECTION 7  ASSEMBLED V2(phi1,phi2)")
    print("=" * 72)
    print("  V2 = E_const(d) + delta(cos^2phi1 + cos^2phi2)")
    print("         + C(d) cos(phi1-phi2) + D(d) cos phi1 cos phi2")
    print("  C(d)      = 2[A K(d) + A2 F1fr(d)]   (factor 2 = inclusion-exclusion)")
    print("  E_const(d)= 2A F0ex(d) + 2A2 F0fr(d) - 2 Ku F0K(d)  (phi-blind cross)")
    print("  delta,D in units mu0 Ms^2 ; K,F0ex in A ; F1fr,F0fr in A2 ; F0K in K")
    for name in fns:
        print("\n  --- %s coefficient functions (dimensionless) ---" % name)
        print("    delta = %.6f" % dip[name]['delta'])
        print("    %5s %12s %12s %12s %12s %12s"
              % ("d", "K(d)", "F1fr(d)", "D(d)", "F0ex(d)", "F0K(d)"))
        for (d, tb), Dv in zip(tb_all[name], dip[name]['D']):
            print("    %5.1f %12.6f %12.6f %12.6f %12.6f %12.6f"
                  % (d, tb['K'], tb['F1fr'], Dv, tb['F0ex'], tb['F0K']))

    # ---- comparison ----
    print("\n" + "=" * 72)
    print("  SECTION 8  PROFILE COMPARISON")
    print("=" * 72)
    p1, p2 = 'P1_lorentz', 'P2_gauss'
    print("    quantity        P1 pi/(1+r^2)    P2 pi exp(-r^2)     P1/P2")
    for key in ['I_ex', 'I_fr', 'I_K', 'I_Z']:
        v1, v2 = sb[p1][key], sb[p2][key]
        print("    %-10s %18.6f %18.6f %11.4f"
              % (key, v1, v2, v1 / v2 if v2 else float('nan')))
    d1, d2 = dip[p1]['delta'], dip[p2]['delta']
    print("    %-10s %18.6f %18.6f %11.4f" % ("delta", d1, d2, d1 / d2))
    print("    Q both = -1 (boundary term, profile-independent)")
    print("\n    K(d), D(d) comparison at selected d:")
    print("    %5s %12s %12s %12s %12s" % ("d", "K_P1", "K_P2", "D_P1", "D_P2"))
    idx = {d: i for i, d in enumerate(dvals)}
    for d in [1.0, 2.0, 3.0, 5.0, 8.0]:
        i = idx[d]
        print("    %5.1f %12.6f %12.6f %12.6f %12.6f"
              % (d, tb_all[p1][i][1]['K'], tb_all[p2][i][1]['K'],
                 dip[p1]['D'][i], dip[p2]['D'][i]))

    # ---- Berry inclusion-exclusion (Step 1b) ----
    print("\n" + "=" * 72)
    print("  SECTION 9  BERRY INCLUSION-EXCLUSION  B_int(d, dphi)")
    print("=" * 72)
    print("  B_int = B[m12] - B[m1] - B[m2] + B[zhat]")
    print("  dphi = phi1 - phi2 ;  expect B_int -> 0 as d -> oo")
    print("  B1 = (B(0) - B(pi))/2 = leading cos(dphi) amplitude (= Berry curvature)")
    for name, fn in fns.items():
        print("\n  --- %s ---" % name)
        print("    %5s %13s %13s %13s %13s %13s"
              % ("d", "B(dphi=0)", "B(pi/2)", "B(pi)", "B0(mean)", "B1(cos-amp)"))
        for d in dvals:
            b_0 = berry_inclusion(fn, d, 0.0)
            b_h = berry_inclusion(fn, d, 0.5 * np.pi)
            b_p = berry_inclusion(fn, d, np.pi)
            B0 = 0.25 * (b_0 + 2.0 * b_h + b_p)   # mean (-> 0 at d -> oo)
            B1 = 0.5 * (b_0 - b_p)                # cos(dphi) amplitude
            print("    %5.1f %13.6f %13.6f %13.6f %13.6f %13.6f"
                  % (d, b_0, b_h, b_p, B0, B1))

    # ---- V17 + V18: dB criterion verification ----
    print("\n" + "=" * 72)
    print("  SECTION 10  dB CRITERION VERIFICATION  (V17 + V18)")
    print("=" * 72)
    print("  V17: identity  A_{phi1} + A_{phi2} = B[m12]  (global rotation)")
    print("  V18: curvature  F = d(B_int)/d(dphi) = -B1 sin(dphi)")
    d_check = 3.0
    for name, fn in fns.items():
        print("\n  --- %s  (d=%.1f) ---" % (name, d_check))
        # V17: integral identity A1 + A2 = B12 (pointwise dPhi1+dPhi2=1)
        for dp in [0.5, 1.5]:
            c = berry_connections(fn, d_check, dp)
            resid = (c['A1'] + c['A2']) - c['B12']
            print("    V17 dphi=%.1f: A1=%.6f A2=%.6f A1+A2=%.6f B12=%.6f"
                  % (dp, c['A1'], c['A2'], c['A1'] + c['A2'], c['B12']))
            print("         resid (A1+A2-B12)=%.3e  rel=%.3e"
                  % (resid, abs(resid) / abs(c['B12'])))
        # V18: numerical derivative of B_int vs -B1 sin(dphi)
        nphi = 32
        phis = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
        Bints = np.array([berry_inclusion(fn, d_check, p) for p in phis])
        dF = np.gradient(Bints, phis[1] - phis[0], edge_order=2)
        B0 = berry_inclusion(fn, d_check, 0.0)
        Bp = berry_inclusion(fn, d_check, np.pi)
        B1 = 0.5 * (B0 - Bp)
        resid18 = np.max(np.abs(dF - (-B1 * np.sin(phis))))
        print("    V18  B1=%.6f  max|dF - (-B1 sin dphi)| = %.3e"
              % (B1, resid18))
        print("         (residual ~ 2|B2| from cos2dphi harmonic; ~0 for P2, "
              "finite for P1)")

    np.savez('skyrmion_theta_coeffs.npz', dvals=dvals,
             **{('%s_%s' % (n, k)): sb[n][k] for n in fns
                for k in ['I_ex', 'I_fr', 'I_K', 'I_Z', 'Q']},
             **{('%s_delta' % n): dip[n]['delta'] for n in fns},
             **{('%s_D' % n): dip[n]['D'] for n in fns},
             **{('%s_Kh' % n): dip[n]['Kh'] for n in fns},
             **{('%s_%s' % (n, q)): np.array([t[1][q] for t in tb_all[n]])
                for n in fns for q in ['K', 'F0ex', 'F1fr', 'F0fr', 'F0K']})
    print("\n  [saved] skyrmion_theta_coeffs.npz")


if __name__ == '__main__':
    import time
    t0 = time.time()
    main()
    print("\n  total time = %.1f s" % (time.time() - t0))

"""Read-only C1--C7 regression check for monomer_radial_1d.py (2026-12-13).

Run with the base Miniconda Python. No call to the profile writer or its main().
Units: E0 and R0. Only the axisymmetric Bloch sector is tested.
"""
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

if __name__ == '__main__':
    sys.dont_write_bytecode = True
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np
import scipy
from scipy.linalg import eigh, solve
from scipy.optimize import brentq
from scipy.special import kv

from monomer_radial_1d import PROFILE, Radial, character, p1, relax

# 来自 README 2026-12-13 登记值。验收阈值按 C1--C7 在运行前固定。
# n, h, E, virial, R_half (informational), theta(0)
GRIDS = ((500, .04, 63.328684, 1.8e-3, 1.15572, 3.068862),
         (1000, .02, 63.375638, 4.5e-4, 1.15735, 3.105278),
         (2000, .01, 63.387372, 1.1e-4, 1.15776, 3.123442))
HEADER_KEYS = ('E_ex', 'E_fr', 'E_K', 'E_Z', 'E', 'R_half', 'R_A')
GRID_ATOL, HEADER_RTOL = 1e-12, 1e-6
ENERGY_RTOL, VIRIAL_RTOL, AXIS_ATOL = 1e-4, .10, 1e-3
RATIO_LO, RATIO_HI = 3., 5.  # 'about four' in C2 and the specified interval in C5
MODE_RTOL = .02
SCALE_REF = ((.90, 1.037), (.95, .248), (1.05, .167), (1.10, .641))
SCALE_RTOL = .02
TAIL_POINTS = (5, 6, 8, 10, 12, 13, 14, 15)
TAIL_RTOL, NODE_ATOL, TRUST_END = .015, .01, 13.7
STEP_ATOL, DE_ATOL = 5e-8, 1e-11


def fmt(values, spec='.7g'):
    return '/'.join(format(x, spec) for x in values)


def maxabs(x):
    return float(np.max(np.abs(x)))


@dataclass
class Result:
    name: str
    summary: str = ''
    errors: list = field(default_factory=list)
    skip: str = ''

    @property
    def status(self):
        if self.skip:
            return 'SKIP'
        if self.name == 'C7':
            return 'INFO'
        return 'FAIL' if self.errors else 'PASS'

    def compare(self, label, actual, ref, tol, *, relative=False):
        delta = actual - ref
        error = abs(delta / ref) if relative and ref != 0 else abs(delta)
        if not error <= tol:
            kind = 'rel' if relative and ref != 0 else 'abs'
            self.errors.append(f'{label}: got {actual:.12g}, expected {ref:.12g}, '
                               f'delta={delta:+.8g}, {kind} error={error:.6g} > {tol:g}')
        return error

    def positive(self, label, x):
        if not (np.isfinite(x) and x > 0):
            self.errors.append(f'{label}: got {x}, expected >0, delta from 0={x:+.8g}')

    def ratios(self, label, values):
        ratios = [a / b if b else np.inf for a, b in zip(values, values[1:])]
        for i, ratio in enumerate(ratios):
            if not RATIO_LO <= ratio <= RATIO_HI:
                self.errors.append(f'{label} pair {i+1}: got {ratio:.8g}, expected '
                                   f'[{RATIO_LO:g},{RATIO_HI:g}], delta from 4={ratio-4:+.6g}')
        return fmt(ratios)


def profile(out):
    # character delegates to energy(parts_out=True), applies all four weights,
    # and uses the original half-height interpolation and R_A quadrature.
    lines = Path(__file__).with_name(PROFILE).read_bytes().decode('ascii').splitlines()
    if len(lines) < 4 or not all(s.startswith('#') for s in lines[:3]):
        raise ValueError('expected three comment headers followed by profile data')
    data = np.loadtxt(lines[3:], comments=None, ndmin=2)
    if data.shape != (2001, 2):
        raise ValueError(f'got {data.shape}, expected (2001, 2), delta rows={len(data)-2001:+d}')
    if not np.isfinite(data).all():
        raise ValueError(f'nonfinite count={np.count_nonzero(~np.isfinite(data))}, expected 0')
    rho, theta = data.T
    rd = Radial(2000, .01)
    out.compare('max grid error', maxabs(rho - rd.rho), 0., GRID_ATOL)
    out.compare('max step error', maxabs(np.diff(rho) - .01), 0., GRID_ATOL)
    out.compare('rho min', rho.min(), 0., GRID_ATOL)
    out.compare('rho max', rho.max(), 20., GRID_ATOL)
    ch = character(rd, theta)
    first = float(lines[3].split()[1])
    out.compare('theta(0) vs first data line', ch['theta0'], first, 0.)
    print(f'ASCII, {len(data)} finite rows, rho=[{rho[0]}, {rho[-1]}], '
          f'max|dh|={maxabs(np.diff(rho)-.01):.3g}, theta0={ch["theta0"]:.12g}, first={first:.12g}')
    fields = lines[2].split('(')[0].split()[1:]
    header = dict(zip(fields[::2], map(float, fields[1::2]), strict=True))
    errors = []
    for key in HEADER_KEYS:
        rel = out.compare(key, ch[key], header[key], HEADER_RTOL, relative=True)
        errors.append(rel)
        print(f'{key:7} {ch[key]:15.10f}  header={header[key]:13.7f}  rel={rel:.3e}')
    out.summary = (f'actual: ASCII finite ndata={len(data)} rho={rho[0]:g}..{rho[-1]:g} '
                   f'h={rho[1]-rho[0]:g} theta0={first:.12g} max header rel={max(errors):.3g}; '
                   f'expected: ndata=2001 rho=[0,20] h=.01 theta0=first data row; '
                   f'header rel<={HEADER_RTOL:g}')
    return theta.copy()


def minima(out):
    states, v = [], []
    for n, h, e_ref, vir_ref, r_ref, axis in GRIDS:
        rd = Radial(n, h)
        print(f'h={h} n={n}, relax(P1 1.1) ...', flush=True)
        theta, res = relax(rd, p1(rd, 1.1))
        ch = character(rd, theta)
        print('  ' + ' '.join(f'{key}={ch[key]:.11g}' for key in (*HEADER_KEYS, 'theta0', 'virial', 'gmax')))
        print(f'  ref E={e_ref} virial={vir_ref} R_half={r_ref} theta0={axis} | '
              f'nit={res.nit} status={res.status} {res.message}', flush=True)
        out.compare(f'h={h} E', ch['E'], e_ref, ENERGY_RTOL, relative=True)
        out.compare(f'h={h} virial', ch['virial'], vir_ref, VIRIAL_RTOL, relative=True)
        out.compare(f'h={h} theta0', ch['theta0'], axis, AXIS_ATOL)
        v.append(ch['virial'])
        states.append((rd, theta, ch))
    ratios = out.ratios('virial', v)
    out.summary = (f'actual E={fmt(c["E"] for _, _, c in states)} virial={fmt(v)} ratios={ratios} '
                   f'theta0={fmt(c["theta0"] for _, _, c in states)}; expected E='
                   f'{fmt(row[2] for row in GRIDS)} virial={fmt(row[3] for row in GRIDS)} '
                   f'ratios=[{RATIO_LO:g},{RATIO_HI:g}] theta0={fmt(row[5] for row in GRIDS)}')
    return states


def hessian(rd, theta):
    size = theta.size
    H = np.empty((size, size), order='F')
    unit = np.zeros(size)
    for i in range(size):
        unit[i] = 1.
        H[:, i] = rd.hessp(theta, unit)
        unit[i] = 0.
    return H


def spectrum(out, states):
    print('Dense full spectrum, raw Hessian divided by grid step for comparison: eig(H)/h.')
    modes = []
    for rd, theta, _ in states:
        h = rd.rho[1]
        values = eigh(hessian(rd, theta), eigvals_only=True, overwrite_a=True)
        count = np.count_nonzero(values > 0)
        if count != theta.size or not np.isfinite(values).all():
            out.errors.append(f'h={h} positive={count}, expected {theta.size}, '
                              f'delta={count-theta.size}, min={values[0]:.9g}, require all finite >0')
        modes.append(values[:3] / h)
        print(f'h={h} positive={count}/{theta.size} raw min={values[0]:.10g} max={values[-1]:.10g} '
              f'cond={values[-1]/values[0]:.5g} first 3 / h={fmt(modes[-1], ".9g")}')
    errs = [out.compare(f'mode {i}', a, b, MODE_RTOL, relative=True)
            for i, (a, b) in enumerate(zip(modes[1], modes[2]), 1)]
    print(f'README: coarse softest 23.1, finer 28.9/89.5/132.2. Pair relative errors={fmt(errs)}')
    out.summary = (f'actual min eig/h={fmt(x[0] for x in modes)} fine={fmt(modes[2])} '
                   f'max pair rel={max(errs):.4%}; expected all {fmt([len(s[1]) for s in states], ".0f")} '
                   f'eigenvalues positive, coarse softest=23.1, fine=28.9/89.5/132.2, '
                   f'fine pair rel<={MODE_RTOL:.0%}')


def scaling(out, state):
    rd, theta, ch = state
    de = []
    for lam, ref in SCALE_REF:
        scaled = np.interp(lam * rd.rho, rd.rho, theta, right=0.)
        diff = rd.energy(scaled) - ch['E']
        de.append(diff)
        out.positive(f'lambda={lam} dE', diff)
        err = out.compare(f'lambda={lam} dE', diff, ref, SCALE_RTOL, relative=True)
        print(f'lambda={lam:.2f} dE={diff:+.10g} ref={ref:+.3f} rel={err:.5%}')
    # Three closest samples, including the unscaled state. Curvature = 2a.
    a, _, _ = np.polyfit([-.05, 0., .05], [de[1], 0., de[2]], 2)
    out.summary = (f'actual dE={fmt(de, "+.8g")} curvature(0.95,1,1.05)={2*a:.8g} E0; '
                   f'expected dE={fmt([ref for _, ref in SCALE_REF], "+.3f")} E0, each >0 '
                   f'and rel<={SCALE_RTOL:.0%}; curvature informational')


def fit_tail(rho, theta, k, lo):
    mask = (rho >= lo) & (rho <= 8.5)
    z = kv(1, k * rho[mask])
    ab, _, rank, _ = np.linalg.lstsq(np.column_stack((z.real, -z.imag)), theta[mask], rcond=None)
    if rank != 2:
        raise ValueError(f'tail fit rank={rank}, expected 2')
    return complex(*ab)


def crossings(x, y, model=None):
    """Use sign changes; interpolate the numerical data and refine analytic roots."""
    nz = np.flatnonzero(y != 0)
    roots = []
    for i, j in zip(nz[:-1], nz[1:]):
        if np.signbit(y[i]) != np.signbit(y[j]):
            root = (x[i] - y[i] * (x[j]-x[i]) / (y[j]-y[i]) if model is None
                    else brentq(model, x[i], x[j]))
            roots.append(root)
    return roots


def residual(rd, shape):
    """Relative L2 and max norms on [3,12]; B twice uses a four-node stencil."""
    rho = rd.rho
    fr, wk, wz = rd.weights
    u = np.zeros_like(rho)  # K1 is singular at zero; this value never enters the window
    u[1:] = shape(rho[1:])

    def B(x):
        return rd.l @ x - rd.ir2 * x

    bu = B(u)
    r = -bu + fr * B(bu) + (wk + wz / 2) * u
    mask = (rho >= 3.) & (rho <= 12.)
    return (np.linalg.norm(r[mask]) / np.linalg.norm(u[mask]),
            maxabs(r[mask]) / maxabs(u[mask]))


def tail(out, states):
    rd, theta, _ = states[-1]
    rho = rd.rho
    fr, wk, wz = rd.weights
    mass = wk + wz / 2
    disc = 1 - 4*fr*mass
    beta = (1 + np.sqrt(complex(disc))) / (2*fr)
    k = np.sqrt(beta)
    print(f'D={disc:.8g} beta={beta:.10g} k={k:.10g} length={1/k.real:.8g} spacing={np.pi/k.imag:.8g}')
    c = fit_tail(rho, theta, k, 7.5)

    def model(x):
        return (c * kv(1, k*x)).real

    print(f'C[7.5,8.5]={c:.12g}. Relative error uses abs(theta_num) as denominator.')
    errors = []
    for r in TAIL_POINTS:
        actual = theta[round(r / rho[1])]
        pred = model(r)
        if r <= TRUST_END:
            if actual == 0:
                out.errors.append(f'rho={r} theta=0, expected nonzero for relative error, prediction={pred}')
            err = out.compare(f'rho={r} analytic vs numerical', pred, actual, TAIL_RTOL, relative=True)
            errors.append(err)
        else:
            err = abs((pred-actual)/actual) if actual else np.inf
        print(f'rho={r:2} numerical={actual:+.11e} model={pred:+.11e} rel={err:.6%} '
              f'{"INFO" if r > TRUST_END else ""}')
    # The analytic expression is a tail model only. Do not count its core extrapolation.
    x = rho[rho >= 4.5]
    analytic = crossings(x, model(x), model)
    numerical = crossings(rho, theta)
    if not analytic or not numerical or max(analytic[0], numerical[0]) > TRUST_END:
        out.errors.append(f'expected first node within trusted range, got {analytic[:1]} vs {numerical[:1]}')
        gap = np.nan
    else:
        gap = out.compare('first node: analytic vs numerical', analytic[0], numerical[0], NODE_ATOL)
        print(f'node 1 analytic={analytic[0]:.9f} numerical={numerical[0]:.9f} gap={gap:.7g}')
    seq_l2, seq_max, control_l2, control_max = [], [], [], []
    for grid, _, _ in states:
        l2, peak = residual(grid, model)
        cl2, cpeak = residual(grid, lambda r: kv(1, .951*r))
        seq_l2.append(l2)
        seq_max.append(peak)
        control_l2.append(cl2)
        control_max.append(cpeak)
        print(f'h={grid.rho[1]} [3,12] L2={l2:.9g} max={peak:.9g} '
              f'control L2={cl2:.9g} max={cpeak:.9g} control/mass={cl2/mass:.9g}')
    ratios = out.ratios('tail residual L2', seq_l2)
    max_ratios = out.ratios('tail residual max', seq_max)
    print(f'L2 ratios={ratios} max ratios={max_ratios}; '
          f'control L2 ratios={fmt(np.array(control_l2[:-1])/control_l2[1:])} '
          f'max ratios={fmt(np.array(control_max[:-1])/control_max[1:])}; '
          f'control continuum={abs(fr*.951**4-.951**2+mass):.9g}')
    out.summary = (f'actual max rel(5..13)={max(errors):.5%} node gap={gap:.6g} '
                   f'R-L2 ratios={ratios} R-max ratios={max_ratios} '
                   f'control L2={fmt(control_l2)} max={fmt(control_max)}; expected '
                   f'rel<={TAIL_RTOL:.2%}, node gap<={NODE_ATOL:g}, residual ratios '
                   f'[{RATIO_LO:g},{RATIO_HI:g}], control ~0.4 independent of h')
    # Diagnostics below never contribute to the verdict.
    band = (rho >= 4.5) & (rho <= 8.5)
    for lo, coeff in ((7.5, c), (4.5, fit_tail(rho, theta, k, 4.5))):
        diff = (coeff*kv(1, k*rho[band])).real - theta[band]
        print(f'INFO fit=[{lo},8.5] C={coeff:.12g} evaluated on [4.5,8.5]: '
              f'max rel={maxabs(diff / theta[band]):.6%} '
              f'rel L2={np.linalg.norm(diff)/np.linalg.norm(theta[band]):.6%}')
    return analytic, numerical


def precision(out, saved, state):
    rd, theta, ch = state
    # main() relaxes the fine-grid result again before writing. Compare the actual
    # file separately from a pure 12-significant-digit round trip of C2.
    rounded = np.array([float('%.12g' % val) for val in theta])
    gf, ef = rd.energy(saved, grad=True)
    gfile, gmem = maxabs(gf), ch['gmax']
    ratio = gfile / gmem if gmem else np.inf
    print(f'max|file-C2|={maxabs(saved-theta):.9g} max|round12(C2)-C2|={maxabs(rounded-theta):.9g} '
          f'max|file-round12(C2)|={maxabs(saved-rounded):.9g}')
    print(f'gmax file={gfile:.9g} C2={gmem:.9g} file/C2={ratio:.8g} '
          f'round12(C2)={maxabs(rd.energy(rounded, grad=True)[0]):.9g}')
    # Hessian 最大本征值约 1.2e9，12 位舍入可把梯度放大到 1e-4。
    # 读盘梯度的假象不能判为未收敛。只检查两步牛顿后的总位移和能量差。
    x, g = saved.copy(), gf
    for step in (1, 2):
        x += solve(hessian(rd, x), -g, assume_a='sym', lower=True, overwrite_a=True)
        g, energy = rd.energy(x, grad=True)
        dx, de = maxabs(x-saved), energy-ef
        print(f'Newton {step}: gmax={maxabs(g):.10g} max|theta-file|={dx:.10g} dE={de:+.10g}')
    out.compare('max|theta-file|', dx, 0., STEP_ATOL)
    out.compare('dE', de, 0., DE_ATOL)
    out.summary = (f'actual gmax={gfile:.5g}->{maxabs(g):.5g} file/C2={ratio:.6g} '
                   f'max|dtheta|={dx:.6g} dE={de:+.6g}; expected gmax(file)~2.7e-4, '
                   f'2 Newton steps max|dtheta|<={STEP_ATOL:g}, |dE|<={DE_ATOL:g}')


def second_node(out, roots):
    def second(values):
        return f'{values[1]:.9f}' if len(values) > 1 else 'not found'
    out.summary = (f'node 2 analytic={second(roots[0])} numerical={second(roots[1])} '
                   f'(rho>{TRUST_END}, noise region, no verdict)')


def main():
    started = perf_counter()
    results = []
    print(f'Python {sys.version.split()[0]} NumPy {np.__version__} SciPy {scipy.__version__}')

    def run(name, fn, *args):
        out = Result(name)
        results.append(out)
        if any(arg is None for arg in args):
            out.skip = 'unavailable input from a failed prerequisite'
            return None
        print(f'\n[{name}] {fn.__name__}', flush=True)
        try:
            return fn(out, *args)
        except Exception as exc:
            out.summary = f'{type(exc).__name__}: {exc}'
            if name != 'C7':
                out.errors.append('calculation incomplete: ' + out.summary)
            return None

    saved = run('C1', profile)
    states = run('C2', minima)
    fine = states[-1] if states else None
    run('C3', spectrum, states)
    run('C4', scaling, fine)
    roots = run('C5', tail, states)
    run('C6', precision, saved, fine)
    run('C7', second_node, roots)
    print(f'\nElapsed {perf_counter()-started:.2f} s. E in E0, rho in R0. Grid order .04/.02/.01')
    print('ID | status | measurements or reason')
    for out in results:
        print(f'{out.name} | {out.status:6} | {out.skip or out.summary}')
        for error in out.errors:
            print('            ' + error)
    return int(any(out.status in ('FAIL', 'SKIP') for out in results))


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python
"""Static, non-computational audit of skyrmion-numerical-tools.

Uses only the Python standard library. It does NOT import or execute numpy, scipy,
sympy, or any numerical script in this repository. Safe to run on any machine with
Python 3.8+.

Checked:
  1. required file presence;
  2. SHA-256 manifest (reference/MANIFEST.sha256) over code, profile and reference data;
  3. Python syntax of every tracked .py file via ast.parse (no execution);
  4. reference summary JSON internal consistency (pair counts, sector flags, J_zz formula,
     256^2 vs 512^2 refinement);
  5. reference CSV shape and K_grid vs K_hankel agreement;
  6. reference profile table shape and header energy;
  7. npz archive readability as a zip container.

Usage:
    python checks/static_check.py

Exit code 0 = all checks PASS, 1 = at least one FAIL. Read-only; writes nothing.
"""
import ast
import csv
import hashlib
import json
import math
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
problems = []
passed = []


def ok(name, detail=""):
    passed.append(name)
    print("[PASS] %-34s %s" % (name, detail))


def fail(name, detail):
    problems.append((name, detail))
    print("[FAIL] %-34s %s" % (name, detail))


def rel_files():
    skip_dirs = {".git", "__pycache__", ".venv", "venv", "results"}
    out = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in skip_dirs or part.startswith("relax_a3_out") for part in rel.parts):
            continue
        out.append(rel)
    return out


REQUIRED = [
    "README.md", "LICENSE", "AGENTS.md", "requirements.txt", ".gitignore", ".gitattributes",
    "monomer_radial_1d.py", "monomer_radial_1d_profile.txt", "check_monomer_radial.py",
    "relax_a3_arbitration.py", "skyrmion_theta_coeffs.py", "skyrmion_radial_profile_coeffs.py",
    "checks/static_check.py", "docs/METHOD_NOTES.md", "docs/REFERENCE_RESULTS.md",
    "docs/AI_AGENT_PROMPT.md", ".github/ISSUE_TEMPLATE/agent-static-audit.md",
    "reference/MANIFEST.sha256", "reference/radial_profile_coeffs.npz",
    "reference/two_body_coefficients.csv", "reference/sweep256_summary.json",
    "reference/refine512_summary.json",
]

missing = [f for f in REQUIRED if not (ROOT / f).is_file() or (ROOT / f).stat().st_size == 0]
if missing:
    fail("files-present", "missing or empty: " + ", ".join(missing))
else:
    ok("files-present", "%d required files" % len(REQUIRED))

# ---------------------------------------------------------------- manifest
manifest = ROOT / "reference" / "MANIFEST.sha256"
manifest_entries = 0
if not manifest.is_file():
    fail("manifest", "reference/MANIFEST.sha256 missing")
else:
    bad = []
    lines = manifest.read_text(encoding="utf-8").splitlines()
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
        if not m:
            bad.append("malformed line: %r" % line)
            continue
        expected, name = m.group(1).lower(), m.group(2).strip()
        p = ROOT / name
        manifest_entries += 1
        if not p.is_file():
            bad.append("missing file: %s" % name)
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            bad.append("%s sha256 mismatch" % name)
    if manifest_entries < 10:
        bad.append("too few manifest entries: %d" % manifest_entries)
    if bad:
        fail("manifest", "; ".join(bad[:5]))
    else:
        ok("manifest", "%d SHA-256 entries match" % manifest_entries)

# ---------------------------------------------------------------- syntax (no execution)
py_files = [p for p in sorted(ROOT.rglob("*.py"))
            if not any(part in {".git", "__pycache__", ".venv", "venv", "results"} or part.startswith("relax_a3_out")
                       for part in p.relative_to(ROOT).parts)]
bad = []
for p in py_files:
    try:
        ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p.relative_to(ROOT)))
    except SyntaxError as exc:
        bad.append("%s: line %s: %s" % (p.relative_to(ROOT), exc.lineno, exc.msg))
if bad:
    fail("python-syntax-ast", "; ".join(bad[:5]))
else:
    ok("python-syntax-ast", "%d .py files parsed (not executed)" % len(py_files))

# ---------------------------------------------------------------- sweep256 summary
SW = ROOT / "reference" / "sweep256_summary.json"
try:
    sw = json.loads(SW.read_text(encoding="utf-8"))
    s_vals = sw["s_values"]
    d_vals = sw["d_values"]
    pairs = sw["pairs"]
    jzz = sw["jzz_valid"]
    excluded = sw["excluded_rows"]
    errs = []
    if len(s_vals) != 6 or len(set(s_vals)) != 6 or sorted(d_vals) != [2, 3, 4, 5, 6, 8]:
        errs.append("unexpected s/d grid: %s x %s" % (s_vals, d_vals))
    if len(pairs) != 6 * 6 * 2:
        errs.append("expected 72 pair records, got %d" % len(pairs))
    if len(jzz) != 6 * 5:
        errs.append("expected 30 valid J_zz entries (d>=3), got %d" % len(jzz))
    valid_grid = {(s, d) for s in s_vals for d in d_vals if d >= 3}
    if {(r["s"], r["d"]) for r in jzz} != valid_grid:
        errs.append("valid J_zz rows do not cover the d>=3 grid")
    if len(excluded) != 6 or {(r["s"], r["d"]) for r in excluded} != {(s, 2) for s in s_vals}:
        errs.append("expected one excluded d=2 row per s")
    by = {}
    for p in pairs:
        key = (round(float(p["s"]), 6), float(p["d"]), p["hel"])
        if key in by:
            errs.append("duplicate pair %s" % (key,))
        by[key] = p
        if p["status"] not in ("gtol", "etol"):
            errs.append("non-converged status %s at %s" % (p["status"], key))
        if not (isinstance(p["gmax"], (int, float)) and p["gmax"] <= 1e-6):
            errs.append("large gmax %s at %s" % (p["gmax"], key))
        in_sector = abs(p["Q"] + 2.0) <= 0.05
        if p["sector_ok"] != in_sector:
            errs.append("sector_ok disagrees with Q at %s" % (key,))
    for row in jzz:
        key_s = (round(float(row["s"]), 6), float(row["d"]), "same")
        key_o = (round(float(row["s"]), 6), float(row["d"]), "opp")
        if key_s not in by or key_o not in by:
            errs.append("missing pair for valid J_zz %s" % (row,))
            continue
        a, b = by[key_s], by[key_o]
        if float(row["d"]) < 3.0:
            errs.append("valid J_zz with d < 3: %s" % (row,))
        if not (a["sector_ok"] and b["sector_ok"]):
            errs.append("valid J_zz outside Q~-2 sector at s=%s d=%s" % (row["s"], row["d"]))
        expect = (a["E"] - b["E"]) / 2.0
        if not math.isclose(expect, row["Jzz"], rel_tol=0, abs_tol=1e-7):
            errs.append("J_zz mismatch at s=%s d=%s: %.9f vs %.9f" % (row["s"], row["d"], row["Jzz"], expect))
    for row in excluded:
        s = round(float(row["s"]), 6)
        a, b = by.get((s, 2.0, "same")), by.get((s, 2.0, "opp"))
        if a is None or b is None:
            errs.append("missing excluded pair at d=2 s=%s" % s)
            continue
        if not (-1.1 < a["Q"] < -0.9 and b["sector_ok"]):
            errs.append("expected Q_same~-1 and Q_opp~-2 at d=2 s=%s" % s)
        if row["Q_same"] != a["Q"] or row["Q_opp"] != b["Q"]:
            errs.append("excluded charges disagree with pair records at d=2 s=%s" % s)
        raw = (a["E"] - b["E"]) / 2.0
        if not math.isclose(raw, row["Jzz_raw_not_physics"], rel_tol=0, abs_tol=1e-7):
            errs.append("excluded raw half-difference mismatch at d=2 s=%s" % s)
    if errs:
        fail("sweep256-summary", "; ".join(errs[:5]))
    else:
        ok("sweep256-summary", "72 pairs, 30 valid J_zz, 6 excluded d=2 rows; Q/status/gmax OK")
except Exception as exc:
    fail("sweep256-summary", "cannot parse/verify: %s: %s" % (type(exc).__name__, exc))

# ---------------------------------------------------------------- refine512 summary
RF = ROOT / "reference" / "refine512_summary.json"
try:
    rf = json.loads(RF.read_text(encoding="utf-8"))
    errs = []
    rp = rf["pairs"]
    if len(rp) != 4 or len(rf["singles"]) != 8 or len(rf["jzz_valid"]) != 2:
        errs.append("unexpected refine record counts: %d pairs, %d singles, %d jzz" %
                    (len(rp), len(rf["singles"]), len(rf["jzz_valid"])))
    rby = {(round(float(p["s"]), 6), float(p["d"]), p["hel"]): p for p in rp}
    for p in rp + rf["singles"]:
        if p["status"] not in ("gtol", "etol"):
            errs.append("non-converged refine status %s" % p["status"])
        if not (isinstance(p["gmax"], (int, float)) and p["gmax"] <= 1e-6):
            errs.append("large refine gmax %s" % p["gmax"])
    for row in rf["jzz_valid"]:
        a = rby.get((round(float(row["s"]), 6), float(row["d"]), "same"))
        b = rby.get((round(float(row["s"]), 6), float(row["d"]), "opp"))
        if a is None or b is None:
            errs.append("missing refine pair for s=%s" % row["s"])
            continue
        expect = (a["E"] - b["E"]) / 2.0
        if abs(expect - row["Jzz"]) > 1e-7:
            errs.append("refine J_zz mismatch s=%s: %.9f vs %.9f" % (row["s"], row["Jzz"], expect))
        if abs(float(row["rel_change_vs_256"])) > 0.01:
            errs.append("refine change >1%% at s=%s: %s" % (row["s"], row["rel_change_vs_256"]))
    if errs:
        fail("refine512-summary", "; ".join(errs[:5]))
    else:
        ok("refine512-summary", "4 pairs, 2 valid J_zz at d=6; within 1% of 256^2; status/gmax OK")
except Exception as exc:
    fail("refine512-summary", "cannot parse/verify: %s: %s" % (type(exc).__name__, exc))

# ---------------------------------------------------------------- CSV
CSV = ROOT / "reference" / "two_body_coefficients.csv"
try:
    rows = list(csv.DictReader(CSV.open("r", encoding="ascii", newline="")))
    fields = ["d", "K_grid", "K_hankel", "D_hankel", "F0ex", "F1fr", "F0fr", "F0K"]
    errs = []
    if not rows or list(rows[0].keys()) != fields:
        errs.append("unexpected CSV header")
    ds = [float(r["d"]) for r in rows]
    if ds != [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]:
        errs.append("unexpected d values: %s" % ds)
    for r in rows:
        vals = [float(r[f]) for f in fields]
        if not all(math.isfinite(v) for v in vals):
            errs.append("non-finite CSV value at d=%s" % r["d"])
            continue
        kg, kh = float(r["K_grid"]), float(r["K_hankel"])
        if abs(kg - kh) > 2e-4 * max(1.0, abs(kh)):
            errs.append("K_grid vs K_hankel disagree at d=%s: %.6g vs %.6g" % (r["d"], kg, kh))
    if errs:
        fail("two-body-csv", "; ".join(errs[:5]))
    else:
        ok("two-body-csv", "9 rows, d=1..12; K_grid matches K_hankel")
except Exception as exc:
    fail("two-body-csv", "cannot parse/verify: %s: %s" % (type(exc).__name__, exc))

# ---------------------------------------------------------------- profile table
PROF = ROOT / "monomer_radial_1d_profile.txt"
try:
    lines = PROF.read_text(encoding="utf-8").splitlines()
    comments = [ln for ln in lines if ln.startswith("#")]
    data = [ln.split() for ln in lines if ln.strip() and not ln.startswith("#")]
    errs = []
    if len(data) != 2001:
        errs.append("expected 2001 rows, got %d" % len(data))
    if len(comments) < 3:
        errs.append("missing header comments")
    if data:
        rho = [float(a[0]) for a in data]
        th = [float(a[1]) for a in data]
        if abs(rho[0]) > 1e-12 or abs(rho[-1] - 20.0) > 1e-6:
            errs.append("unexpected rho endpoints: %g .. %g" % (rho[0], rho[-1]))
        if any(abs((rho[i + 1] - rho[i]) - 0.01) > 1e-9 for i in range(len(rho) - 1)):
            errs.append("profile grid is not uniform h=0.01")
        if any(not math.isfinite(v) for v in th) or max(abs(v) for v in th) > 3.2:
            errs.append("profile theta out of range")
        if abs(th[0] - math.pi) > 0.03:
            errs.append("theta(0) boundary artifact larger than expected: %.5f" % th[0])
    head = " ".join(comments)
    m = re.search(r"(?:^|\s)E\s+([0-9]+(?:\.[0-9]+)?)", head)
    if not m or abs(float(m.group(1)) - 63.3873723) > 1e-5:
        errs.append("header energy E not found or not 63.3873723 (%s)" % (m.group(1) if m else "missing"))
    if errs:
        fail("profile-table", "; ".join(errs[:5]))
    else:
        ok("profile-table", "2001 rows, h=0.01, rho=0..20, header E=63.3873723")
except Exception as exc:
    fail("profile-table", "cannot parse/verify: %s: %s" % (type(exc).__name__, exc))

# ---------------------------------------------------------------- npz container
NPZ = ROOT / "reference" / "radial_profile_coeffs.npz"
try:
    with zipfile.ZipFile(NPZ) as zf:
        names = zf.namelist()
    need = {"dvals.npy", "single_I_ex.npy", "single_Q.npy", "delta.npy", "K.npy", "D.npy", "Kh.npy"}
    miss = sorted(need - set(names))
    if miss:
        fail("reference-npz", "missing members: " + ", ".join(miss))
    else:
        ok("reference-npz", "%d npy members present (zip readable)" % len(names))
except Exception as exc:
    fail("reference-npz", "cannot read zip container: %s: %s" % (type(exc).__name__, exc))

# ---------------------------------------------------------------- docs handoff sanity
try:
    errs = []
    prompt = (ROOT / "docs" / "AI_AGENT_PROMPT.md").read_text(encoding="utf-8")
    tmpl = (ROOT / ".github" / "ISSUE_TEMPLATE" / "agent-static-audit.md").read_text(encoding="utf-8")
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    if "python checks/static_check.py" not in prompt or "selftest-periodic" not in prompt:
        errs.append("AI prompt missing static_check command or selftest-periodic prohibition")
    if "python checks/static_check.py" not in tmpl or "selftest-periodic" not in tmpl:
        errs.append("issue template missing static_check command or selftest-periodic prohibition")
    if "static_check.py" not in agents:
        errs.append("AGENTS.md missing static_check reference")
    if errs:
        fail("agent-handoff-docs", "; ".join(errs))
    else:
        ok("agent-handoff-docs", "prompt/template/AGENTS.md present with static-only rule")
except Exception as exc:
    fail("agent-handoff-docs", str(exc))

# ---------------------------------------------------------------- result
print("-" * 78)
if problems:
    print("STATIC CHECK FAIL: %d passed, %d failed" % (len(passed), len(problems)))
    sys.exit(1)
print("STATIC CHECK PASS: %d checks passed; no numerical code was executed" % len(passed))
sys.exit(0)

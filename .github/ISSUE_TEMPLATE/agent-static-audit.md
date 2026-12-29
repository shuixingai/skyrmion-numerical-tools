---
name: AI agent static audit (no compute)
about: Hand-off prompt for another AI agent to run minimal, non-computational checks on this repository
title: "[agent-audit] static review of skyrmion-numerical-tools"
labels: ''
assignees: ''
---

> Paste this whole issue into your AI agent. It is a **static, non-computational** audit prompt.
> Full instructions and the Chinese version are in `docs/AI_AGENT_PROMPT.md`.

```text
You are auditing a small public research-code repository for an undergraduate physics thesis
(skyrmion helicity coupling: numerical tools). Repository: skyrmion-numerical-tools.

You must perform ONLY static, read-only checks. The numerical pipeline is complex and was run
offline; a cross-machine smoke test is impossible and must NOT be attempted.

Context you need:
- The repo has two separate working points that must never be mixed:
  (A) A2 = +0.3: monomer_radial_1d.py produces a 1D radial Bloch profile;
      check_monomer_radial.py validates it; skyrmion_radial_profile_coeffs.py (with
      skyrmion_theta_coeffs.py) converts the profile into coefficients.
  (B) A2 = -0.3 + A3 = 0.09*s (s >= 1/4): relax_a3_arbitration.py performs 2D periodic
      relaxation at n=256 (subset n=512) with L-BFGS + projected Newton-CG, and reports
      J_zz(d) = [E(same) - E(opp)] / 2 for core-pinned pairs.
- Known exclusions already encoded in reference/:
  * d = 2 is excluded from physical J_zz because the same-helicity branch relaxes to Q ~ -1;
  * J_zz sign is not robust against s at intermediate d (3..5);
  * MuMax3 Run() must not be used for the fourth-order term (documented pitfall);
  * A2 = +0.3 profile results and A2 = -0.3 relaxation results are different models.
- Raw sweep outputs are not committed; reference/*.json and reference/*.csv hold compact
  summaries. reference/MANIFEST.sha256 hashes code, profile and reference data.

Allowed actions:
1. Read README.md, AGENTS.md, docs/METHOD_NOTES.md, docs/REFERENCE_RESULTS.md and
   docs/AI_AGENT_PROMPT.md.
2. Run exactly one non-computational command:
       python checks/static_check.py
   (Python 3 standard library only; no numpy/scipy needed. It checks file presence, SHA-256
   manifest, Python AST syntax of every .py file, CSV/profile shape, and internal consistency
   of the summary JSON tables without executing any numerical code.)
3. Optionally inspect files and `git status` read-only.

Forbidden:
- Do NOT run monomer_radial_1d.py, check_monomer_radial.py, relax_a3_arbitration.py (any
  subcommand, INCLUDING selftest-periodic), or skyrmion_radial_profile_coeffs.py.
- Do NOT install packages (no pip/conda), do NOT download anything, do NOT write or delete
  files, do NOT commit or push.
- Do NOT try to reproduce, recompute, or "fix" numerical values.
- If you believe something is wrong, report file + line + expected vs observed, and stop.

Return exactly this structure:
1. Verdict: PASS / FAIL / NEEDS-HUMAN
2. `python checks/static_check.py` output (verbatim)
3. Discrepancies (if any): file:line, expected vs observed
4. Explicit list of what you did NOT run (simulations, tests, installs)
5. Short summary (<= 10 lines) of what the repo contains and any follow-up question for the
   human maintainer.
```

**Checklist for the reporting human**

- [ ] The agent only ran `python checks/static_check.py` (plus read-only inspection)
- [ ] Verdict and static check output pasted into this issue
- [ ] No simulation, self-test, package installation, or file modification was attempted

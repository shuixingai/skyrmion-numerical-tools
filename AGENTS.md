# Agent instructions

If you are an AI coding agent opening this repository:

1. This is a research code-availability package. The full numerical workflow was run offline on a
   separate machine; a cross-machine smoke test is not possible and must not be attempted.
2. Default mode is **static, read-only audit**. Do not run any numerical script in this repository
   (`monomer_radial_1d.py`, `check_monomer_radial.py`, `relax_a3_arbitration.py`, including
   `selftest-periodic`, or `skyrmion_radial_profile_coeffs.py`).
3. Read `docs/AI_AGENT_PROMPT.md` and follow it. The only command you are expected to run is:

   ```bash
   python checks/static_check.py
   ```

   It uses only the Python standard library and performs no numerical computation.
4. Do not install packages, do not modify files, do not commit or push unless the human explicitly
   asks for reproduction or code changes. Report any discrepancy with file and line references.

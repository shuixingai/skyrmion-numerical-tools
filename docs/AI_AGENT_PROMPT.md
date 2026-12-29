# AI Agent Hand-off Prompt: Static Audit Only

**Why this exists.** The full numerical workflow (2D periodic relaxation sweeps of 6 `s`
values x 6 distances x 2 helicities, 256^2, plus 512^2 refinement, plus a 4-minute coefficient
pipeline) was executed on the author's machine. Uploading/downloading and smoke-testing that
workflow on another machine is neither possible nor safe, so this repository provides a
**minimal, non-computational audit** that any AI coding agent can perform in seconds.

**How to use it.**
- Open a new GitHub issue and choose the template `AI agent static audit (no compute)`; the
  prompt is preloaded in the issue body. Paste the issue into your agent.
- Or paste the English or Chinese prompt below into any agent that has the repository checked
  out locally.

The only command the agent needs is `python checks/static_check.py`, which uses only the
Python standard library. No scientific packages, downloads, or simulation runs are required.

---

## Prompt (English): copy from here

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

## 中文提示词：从这里复制

```text
你在审查一个本科物理毕业论文的小型公开研究代码仓库（skyrmion helicity coupling: numerical tools），
仓库名为 skyrmion-numerical-tools。

只做静态、只读检查。完整数值流程很重且是在作者本机离线运行的；跨机器冒烟测试不可能，也不要尝试。

你需要知道的背景：
- 仓库有两个不能混用的工作点：
  (A) A2 = +0.3：monomer_radial_1d.py 求 1D 轴对称 Bloch 剖面；check_monomer_radial.py 做回归检查；
      skyrmion_radial_profile_coeffs.py（依赖 skyrmion_theta_coeffs.py）把剖面转成系数表。
  (B) A2 = -0.3 + A3 = 0.09*s（s >= 1/4）：relax_a3_arbitration.py 做 2D 周期格点弛豫
      （主网格 n=256，部分 n=512），用 L-BFGS + projected Newton-CG，输出
      J_zz(d) = [E(same) - E(opp)] / 2（核心钉扎）。
- 已在 reference/ 中编码的已知排除项：
  * d = 2 的 same-helicity 会掉进 Q ~ -1 扇区，不能当双 skyrmion 的 J_zz（已从有效表剔除）；
  * 中程 d 的 J_zz 符号对 A3 参数 s 不稳健，不能当材料预测；
  * 四阶阻挫项不要用 MuMax3 Run() 做时间演化（已写在方法学坑里）；
  * A2 = +0.3 的剖面系数结果与 A2 = -0.3 的弛豫结果属于不同模型。
- 原始 sweep 输出没有入库；reference/*.json 和 reference/*.csv 是紧凑汇总；
  reference/MANIFEST.sha256 覆盖代码、剖面和参考数据的哈希。

允许的操作：
1. 阅读 README.md、AGENTS.md、docs/METHOD_NOTES.md、docs/REFERENCE_RESULTS.md、
   docs/AI_AGENT_PROMPT.md。
2. 只运行这一条非计算命令：
       python checks/static_check.py
   （只用 Python 3 标准库，不需要 numpy/scipy；检查文件存在性、SHA-256、所有 .py 的 AST 语法、
   CSV/剖面表形状、reference 汇总 JSON 的内部一致性；不会执行任何数值代码。）
3. 可以只读查看文件或 `git status`。

禁止：
- 不要运行 monomer_radial_1d.py、check_monomer_radial.py、relax_a3_arbitration.py（任何子命令，
  包括 selftest-periodic）、skyrmion_radial_profile_coeffs.py。
- 不要 pip/conda 安装，不要下载，不要写或删文件，不要 commit/push。
- 不要试图复算或“修正”数值。如果发现可疑处，给出 file:line + 期望 vs 观察值即可。

输出固定格式：
1. 结论：PASS / FAIL / NEEDS-HUMAN
2. `python checks/static_check.py` 的原始输出
3. 差异列表（如有）：file:line、期望 vs 观察
4. 明确列出“没有运行”的内容（模拟、测试、安装）
5. 不超过 10 行的仓库内容摘要 + 给维护者的问题（如有）
```

---

## Human notes

- `python checks/static_check.py` exits `0` on PASS and `1` on FAIL; it prints one line per
  check group and details for the first failures.
- The prompt deliberately tells the agent **not** to run `selftest-periodic`: that command
  is cheap, but running any numerical entry point is out of scope for a non-compute hand-off.
  Humans and CI may run it (see `README.md`).
- To refresh the audit after an intentional change, update `reference/MANIFEST.sha256` (see
  its header comment) and commit it together with the change.

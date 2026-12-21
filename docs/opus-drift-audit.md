# Opus 5.5 Drift Audit (2026-10-13 to 2026-12-21)

A one-off audit (initially 2026-12-06, extended through 2026-12-21; not a CLI subcommand) of
whether `claude-opus-5-5` degraded in quota accounting, task quality, or reasoning behavior across
two+ months of Claude Code usage, separating Claude Code harness and user-config changes from
model behavior.

**Summary verdict:**

- **Usage limits and quota:** No nerf through `2026-12-21`. Five-hour hit budgets (`38` clean,
  Oct 15–Dec 20), five-hour rate-limit log residuals (`144` whole windows, Nov 12–Dec 21;
  `fit-log --step 2026-12-15` gives `×1.001`, 80%: `0.995–1.007`; `--step 2026-12-11` gives
  `×1.000`, 80%: `0.995–1.003`), and Pro's 7-day-to-5-hour ratio (`7.64%` overall; `7.67%` from
  Dec 15 vs `7.64%` before) are flat within about `±1–2%`. One Team Standard window on Dec 18
  (`-46.0pp`) reflects external usage on that seat (small `1–4pp` steps under the `≥8%` jump
  filter, corroborated by `7d` gaps and a flagged `+23%` jump the next day); excluding it,
  `rms = 1.76pp` and all `18` clean windows in Dec 15–21 match predicted usage within `-1.4pp` to
  `+1.0pp`.
- **Task quality, reliability, output integrity, and coding rigor:** No degradation quantitatively
  or in qualitative spot-checks of paired early-vs-late and Dec 14–21 coding/debugging sessions.
  Clean user pushback (`-0.11pp/30d`, $p = 0.527$), apologies (`-0.01pp/30d`, $p = 0.294$), all
  tool errors (`-0.19pp/30d`, $p = 0.151$), `Bash` errors (`-0.21pp/30d`, $p = 0.160$), edit
  churn, and post-edit test runs (`63–68%` in Dec 7–21) are flat or improved; user interrupts
  (`-0.52pp/30d`, $p = 0.010$) and `Edit` error rate (`-0.85pp/30d`, $p = 0.048$) both improved.
  A full-corpus output-integrity scan (`20.81M` characters, `85,554` messages through Dec 21)
  found zero garbled text, script switches, repetition loops, stutters, or `max_tokens`
  truncations (still only the single Nov 13 fabricated `<system-reminder>` tag and Nov 26 inline
  command-name slip from the earlier span; zero new glitches in Dec 7–21).
- **Thinking depth and verbosity:** Still only the same two sharp downward steps and no continuous
  decay or December shift:
  1. **2026-11-10 (following `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` at `2026-11-09 22:37 UTC`):**
     Thinking tokens stepped down `~12–18%` per message (`~25%` per prompt), deep-reasoning
     turns (`>500` thinking tokens) fell `~22–26%` relative to baseline, and zero-thinking
     turns rose `+4pp`. Same-version `v2.1.321` transcripts confirm that enabling this flag,
     which reverted feature flags and betas to built-in code defaults, caused the overnight beta
     and system-prompt switch, making it the primary candidate cause rather than a version upgrade
     or model nerf (see Limits).
  2. **2026-12-01 (`11:27 UTC`):** A second drop in reply length and thinking depth aligned
     with adding a conciseness section (`## Length`) to the user's `~/.claude/CLAUDE.md`.
  3. **Dec 1 – Dec 21 stability:** Within December (`n = 21,841`), both the linear trend and the
     Dec 15 step are null on `P(think == 0)` ($p = 0.20 / 0.21$), `log(think | >0)` ($p = 0.63 /
     0.44$), `P(think > 500)` ($p = 0.70 / 0.17$), and `log1p(non_think_out)` ($p = 0.36 / 0.38$).
     A 10-day step scan (Dec 11–20) finds only a small 2-day uptick in zero-thinking turns on
     Dec 20–21 (`+3.9pp`, raw $p = 0.031$, not significant after multiple-testing correction;
     conditional thinking length flat at $p = 0.41$).

## Data and method

Measured on one user's **Claude Pro** accounts and, from Dec 3, one **Claude Team Standard** seat,
matching the dataset behind [`README.md`](../README.md).
No message text, personal project names, or transcript excerpts are stored in this repository.

- **Transcripts:** `2,892` JSONL files (`2,753` outside `/tmp/*`) covering `2026-10-12` to
  `2026-12-21`. Globally deduplicated by `message.id` (merging streaming content blocks and taking
  final/max `usage`) and user `uuid` (preventing `--resume` double-counting): **`85,554`
  `claude-opus-5-5` messages** (`82,865` interactive main-thread, `2,689` subagent; temporary
  `/tmp/*` test directories excluded).
- **Behavioral cohort:** Interactive main-thread Opus sessions with `effort=high` or
  pre-`api-request` logging (`82,655` messages across regimes, excluding `207` `effort=xhigh` and
  `3` `effort=low`; `82,622` with `thinking_tokens` logged). Subagents are checked separately.
- **Thinking signal:** Signed thinking text is redacted in transcripts; exact thinking counts
  come from `message.usage.output_tokens_details.thinking_tokens`, which is logged across the
  full Oct 13–Dec 21 span.
- **Statistical controls:** Regressions include project fixed effects, `log1p(context_tokens)`,
  and `log1p(prompt_chars)` (plus `stop_reason` in joint trend/step models), with standard
  errors clustered by session. Human-prompt friction and willingness filters exclude
  auto-compaction continuation summaries (`isCompactSummary` / continuation prefix) and
  `<task-notification>` messages, and strip `<pasted_content ...>` blocks, because the 2026-10-27
  switch to a 200K compaction window tripled continuation summaries and otherwise creates a
  spurious pushback spike.
- **Output-integrity scan:** Swept all `85,554` deduplicated `claude-opus-5-5` messages through
  Dec 21 (`29,088` text-bearing, `20.81M` output characters) for the checks in "Output integrity
  and self-corrections", plus corrupted `Write`/`Edit` inputs. Every regex hit was manually
  inspected to filter out markdown layout, code/LaTeX, proper nouns, and discussions of encoding
  or bugs.
- **Quota data:** Collected `store.json.gz` merged with the full status-line `rate-limits.tsv`
  (`96,616` requests, `724` compactions, `174` hits, `16,578` rate-limit lines, `2026-11-12` to
  `2026-12-21`), evaluated with [`fit.py`](../src/cc_compact_tuning/fit.py) and
  [`fit_log.py`](../src/cc_compact_tuning/fit_log.py).

## 1. Usage limits and quota

### 5-hour hit windows (`fit.py`, Oct 15 – Dec 20)

`38` clean hit windows out of `46` (`19` with Opus share ≥ 90%; `1` new clean Pro hit on Dec 20 at
`100.6%`, plus `1` flagged Team window on Dec 19 with an unexplained `+23%` external-usage jump).
Full-period fit: budget `10.0M` input units, `read = 0.0284`, `out = 8.22`, `sonnet = 1.76`,
`fable = 1.93`, `rms = 3.07%` (dof-adjusted `3.30%`, leave-one-out `3.71%`).

- **All clean hits (`n = 38`):** Spearman $\rho = -0.011$ ($p = 0.947$); log-linear slope
  `-0.93%` per 30 days ($p = 0.328$).
- **Opus ≥ 90% hits (`n = 19`):** Spearman $\rho = -0.393$ ($p = 0.096$); log-linear slope
  `-1.77%` per 30 days ($p = 0.021$, pulled by one `93.6%` window on Dec 15 alongside `99.1%` on
  Dec 14 and `100.6%` on Dec 20, all inside the `3.07%` fit rms).
- **Joint time-slope fit (`n = 38`):** budget drift `-1.24%` per 30 days (`rms = 3.02%` vs
  `3.07%` without slope).

| Week (Mon) | Opus ≥ 90% hits | Mean rel. budget (`1.00` = avg) | Range |
|---|---:|---:|---|
| 2026-10-12 | 3 | 1.005 | 0.996–1.013 |
| 2026-10-19 | 2 | 1.008 | 1.003–1.012 |
| 2026-10-26 | 5 | 1.015 | 1.005–1.022 |
| 2026-11-02 | 2 | 1.005 | 1.000–1.010 |
| 2026-11-09 | 1 | 0.989 | 0.989 |
| 2026-11-16 | 2 | 0.965 | 0.940–0.990 |
| 2026-11-23 | 1 | 1.016 | 1.016 |
| 2026-12-14 | 3 | 0.977 | 0.936–1.006 |

### 5-hour rate-limit log (`fit_log.py`, Nov 12 – Dec 21)

`144` whole windows (`122` Pro, `22` Team Standard; `2` skipped for unexplained jumps; `91` with
Opus share ≥ 85%). Full-period per-plan fit: Pro budget `10.43M` input units, `cw5 = 2.00`,
`read = 0.0372`, `out = 8.03`, `sonnet = 1.38`, Team budget `×1.243` Pro's, `rms = 4.22pp`,
`median |error| = 0.52pp` (excluding the Dec 18 Team external-usage outlier below: `rms = 1.76pp`,
`median |error| = 0.48pp`).

- **Budget step tests:** `fit-log --step 2026-12-15` (`125` windows before vs `19` from then)
  gives `×1.001` (80%: `0.995–1.007`); `--step 2026-12-11` (`114` vs `30`) gives `×1.000`
  (80%: `0.995–1.003`). Scanning every candidate date from Dec 11 to Dec 20 stays within
  `0.998–1.001`.
- **Opus ≥ 85% `pred / obs` (`< 1` means tighter limit):** Excluding the Dec 18 Team outlier
  (`n = 90`): Spearman $\rho = -0.033$ ($p = 0.760$); log-linear slope `-0.53%` per 30 days
  ($p = 0.409$). (Including it, `n = 91`: $\rho = -0.060$, $p = 0.573$.)
- **Weekly medians (`pred / obs`, Opus ≥ 85%):** `wk 11-16: 0.999` (`n = 23`, IQR `0.987–1.003`),
  `wk 11-23: 1.002` (`n = 21`, IQR `0.995–1.010`), `wk 11-30: 0.994` (`n = 9`, IQR `0.990–1.003`),
  `wk 12-07: 1.001` (`n = 20`, IQR `0.988–1.006`), `wk 12-14: 0.997` (`n = 16`, IQR `0.990–1.003`),
  `wk 12-21: 0.987` (`n = 2`, IQR `0.980–0.995`).
- **Latest clean windows (Dec 15–21):** All `18` clean windows (both Pro and Team) match
  predicted usage within `-1.37pp` to `+0.99pp` (e.g., Dec 19 Pro `99.0%` vs `99.5%`, Dec 20 Pro
  `95.0%` vs `95.3%` and `99.0%` vs `98.3%`, Dec 21 Team `51.0%` vs `51.2%` and Pro `20.0%` vs
  `19.4%`).
- **Dec 18 Team outlier:** One Team Standard window (`Fri 12-18 14:10`, `obs = 95%`,
  `pred = 49.0%`, `err = -46.0pp`) drives `rms` from `1.76pp` to `4.22pp`. Time-sliced checks
  show `14:10–16:50` matched local tokens closely (`25%` vs `23%` pred), then `16:50–18:01` rose
  `+70pp` against `25%` local in `1–4pp` steps (slipping below the `≥8%` single-step jump filter).
  Surrounding `7d` gaps on that seat (`+5%` Thu→Fri, `+19%` Fri evening→Sat morning, a flagged
  `+23%` jump Sat night, `+4%` Sat→Mon) confirm external usage on the Team seat rather than a
  quota cut; clean Team windows immediately afterward on Sat/Mon match `±1.4pp`.

### 7-day weekly limit (Nov 12 – Dec 21)

- **Pro (`123` windows, `14` weekly accounts):** `1%` of 7d = `7.64%` of 5h (80%: `7.58–7.72`),
  flat across all full weeks (`7.59`, `7.49`, `7.72`, `7.59`, `7.53`, `7.61` in `wk 11-09`
  through `wk 12-14`; `7.67%` from Dec 15 vs `7.64%` before).
- **Team Standard (`23` windows, `3` weekly accounts):** `1%` of 7d = `6.00%` of 5h (80%:
  `5.87–6.10`; clean earlier accounts `6.10%`, third week `5.82%` due to the Dec 18–19
  external-usage windows).
- Client-side `tengu_amber_tally` credits (`10,000` credits/5h on Pro, `1,833` credits/MTok for
  `claude-opus-5-5`) were unchanged when last cached; the flag is no longer refreshed while
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` is set.

## 2. Quality, tool reliability, and coding rigor

### Friction and error trends

Project fixed-effects linear trends (interactive `effort=high`/pre-API, Oct 13–Dec 21,
session-clustered SEs):

| Metric | Sample | Slope / 30d | $z$ | $p$ | Weekly range |
|---|---:|---:|---:|---:|---|
| Clean user pushback rate | 8,243 follow-ups | `-0.11pp` | `-0.63` | `0.527` | `0.00%–3.32%` |
| User interrupt rate | 10,097 prompts | **`-0.52pp`** | **`-2.57`** | **`0.010`** | `0.58%–2.60%` |
| Assistant apology rate | 82,655 msgs | `-0.01pp` | `-1.05` | `0.294` | `0.00%–0.05%` |
| All tool error rate | 82,596 calls | `-0.19pp` | `-1.43` | `0.151` | `1.39%–3.47%` |
| `Bash` error rate | 62,608 calls | `-0.21pp` | `-1.40` | `0.160` | `1.52%–3.58%` |
| `Edit` error rate | 3,282 calls | **`-0.85pp`** | **`-1.98`** | **`0.048`** | `0.00%–3.35%` (`0.64–0.69%` in Dec 7–20) |

### Coding rigor and per-prompt effort

- **Edit churn and verification (`1,093` edit turns across 11 weeks):** Flat to slightly stronger
  verification. Edits per edited file ranged `1.30–2.42` (`1.57` in wk Dec 7, `2.09` in wk Dec 14,
  `1.30` in wk Dec 21); same-file re-edit rate ranged `31.3%–49.6%` (`31.3%`, `43.5%`, `33.3%` in
  Dec 7–21); post-edit test/check execution remained high at `68.0%`, `63.0%`, and `66.7%` in
  Dec 7–21 (vs `34.3%–59.8%` in Oct).
- **Per-human-prompt tool willingness (`n = 10,097` clean prompts excluding `<task-notification>`,
  project + `log1p(prompt_chars)` FE, session-clustered SEs, vs pre-Nov 10 baseline):**

| Per-prompt metric | Baseline (pre-Nov 10, `3,607`) | Nov 10–30 (`3,049`) | Dec 1–6 (`657`) | Dec 7–14 (`1,747`) | Dec 15–21 (`1,037`) |
|---|---:|---:|---:|---:|---:|
| `P(0 tools / memory-only)` | `0.188` | `+0.041` ($p = 0.082$) | `+0.065` ($p = 0.027$) | **`+0.116`** ($p = 0.0002$) | `+0.086` ($p = 0.013$) |
| `log1p(tools / prompt)` | `1.488` | `-0.031` ($p = 0.567$) | `-0.143` ($p = 0.039$) | **`-0.290`** ($p = 0.0001$) | `-0.155` ($p = 0.076$) |
| `log1p(steps / prompt)` | `1.779` | `-0.018` ($p = 0.680$) | `-0.102` ($p = 0.063$) | **`-0.218`** ($p = 0.0001$) | `-0.109` ($p = 0.113$) |
| `P(Skill invoked)` | `0.026` | `+0.005` ($p = 0.359$) | `+0.012` ($p = 0.211$) | `-0.010` ($p = 0.122$) | `+0.005` ($p = 0.542$) |
| `P(web / search tool used)` | `0.129` | `+0.031` ($p = 0.055$) | `-0.025` ($p = 0.420$) | **`-0.107`** ($p < 10^{-4}$) | **`-0.073`** ($p = 0.0013$) |
| `log1p(total thinking / prompt)` | `6.601` | **`-0.286`** ($p = 0.0004$) | **`-0.509`** ($p < 10^{-4}$) | **`-0.738`** ($p < 10^{-4}$) | **`-0.532`** ($p < 10^{-4}$) |

Dec 15–21 rebounded partway toward Dec 1–6 compared to Dec 7–14 on tools/prompt, steps/prompt,
and thinking/prompt, while `P(Skill)` stayed flat throughout. The lower Dec web/search rate
follows the Nov 29 shopping-research skill edit reducing search calls plus a heavier share of
local coding/follow-up Q&A turns.

### Output integrity and self-corrections

Manual verification of every automated hit across `20.81M` output characters (through Dec 21)
shows zero new glitches in Dec 7–21 and no garbled output or token-corruption drift:

| Check | Real glitches | Notes |
|---|---:|---|
| Control chars / `\ufffd` / mojibake / combining bursts | `0` | `2` `\ufffd` matches (Nov 16, Nov 22) explained terminal/VM encoding; `0` in Dec 7–21 |
| Unexpected script switch (absent from session input) | `0` | `0` in prose; `3` in `Write` calls (pre-Dec 7) were intentional i18n/bidi unit tests |
| Repetition loops (n-gram, repeated lines, triple words, 4+ char runs) | `0` | Pre-Dec 7 hits were markdown tables/lists; `0` in Dec 7–21 |
| Double-word stutters (`the the`, `is is`, etc.) | `0` | All `41` pre-Dec 7 and `16` Dec 7–21 hits were heading→paragraph starts, code/table syntax, or valid phrases |
| Glued tokens, consonant runs, mid-word symbol/casing glitches | `0` | All hits were emails, LaTeX, camelCase identifiers, or brand names |
| Truncations (`max_tokens`), unclosed fences, empty `end_turn` | `0` | `refusal`: `3` total (`2` pre-Nov 10, `1` Nov 23, `0` Dec 1–21) |
| User prompts mentioning garbling, gibberish, loops, or truncation | `0` | All `20` pre-Dec 7 and `14` Dec 7–21 matches referenced project code, slides, or pasted text |
| Leaked harness/system tags (`<\|…\|>`, `<antml:…>`, `<system-reminder>`) | `1` | Nov 13 only (fabricated `<system-reminder>` completion tag immediately caught and reverted); `0` in Dec 7–21 |

- **Inline mid-sentence stumbles** (`... correction:`, `wait, no`, `scratch that`, `actually, no`):
  still `1` genuine instance across `20.81M` characters (the Nov 26 command-name slip; the `1`
  raw regex hit in Dec 7–21 was a false positive), with no trend over time.
- **Explicit prior-claim `Correction:` / reversal notices:** Jumped starting **2026-11-23**, the
  exact day `## Holding and changing positions` was added to `~/.claude/CLAUDE.md` (instructing
  explicit `"I said X earlier; I now think Y because Z"` reversals), and remained low in Dec 7–21
  (`9` strict reversal hits / `3.02M` chars = `2.98/1M` in Dec 7–14; `2` / `1.76M` = `1.14/1M` in
  Dec 15–21, compared to `15` / `2.73M` = `5.49/1M` in Nov 23–30 under the same strict matcher).

### Qualitative session audit

Eighteen transcripts from Oct 14–Dec 5 were read end-to-end (paired early vs. late sessions on
four recurring workspaces plus explicit user-complaint sessions), supplemented by a spot-check of
multi-step coding/debugging sessions from Dec 14–21 (`v2.1.353`) and all `3` lazy/skip keyword
mentions in Dec 7–21 (all rule/skill edits rather than model complaints).

- **Software engineering and debugging:** Late (Dec 4–5 and Dec 14–21) multi-step feature,
  code-review, and cross-layer debugging sessions matched early (Oct 30–Nov 3) ones on
  root-causing, auditing subagent findings, diagnosing test races/flakes, running post-edit
  checks, and keeping tool error rates low (`0–1.5%` in recent 74–756 message coding sessions).
- **Explicit user corrections:** A small cluster of late-Nov / Dec 1 complaints involved
  non-coding shopping/reference queries (skipping a research skill for a quick comparison,
  omitting one product variant on a first pass, and citing late-2025 benchmarks before
  re-searching). Inspection showed that one prominent "you should have searched online" session
  (Nov 30) actually ran on **Sonnet 5.5** via `/model`, one Dec 1 correction was a training-cutoff
  behavior change, and early sessions (Oct 15–Nov 7) had comparable occasional misses (forgetting
  a local wrapper script, using the wrong subagent model, correcting a stale rate claim).

## 3. Thinking depth, verbosity, and harness separation

### Harness and user-config timeline

Inspecting `api-request` and `api-request-shape` records alongside `CLAUDE.md` snapshots
reveals four harness/config shifts across `v2.1.296`–`v2.1.353` (and no new shift after Dec 1):

1. **`A` (Oct 14 – Nov 9, normal prompt, `n = 25,164`):** Baseline system prompt (`block 1 = 2,025`
   chars) with `inline-tools-2026-09-15`, `advisor-tool-2026-03-01`, and
   `message-threads-2026-08-12`. Thinking was stable within `A`.
2. **`B` (Oct 26 – Nov 9, long-prompt A/B test, `n = 11,046`):** A GrowthBook-gated ~15K-char
   XML system prompt (`v2.1.310`–`v2.1.319`, `block 1 = 2,876` chars) that explicitly instructed
   the assistant to announce its plan before the first tool call and give brief progress updates
   while working.
3. **`C` → `D` (Nov 9 `22:37 UTC` flag toggle, then `v2.1.328` on Nov 19):**
   - At `2026-11-09 22:37 UTC`, the user set `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` to
     opt out of server-side `atis` (`x-cc-atis`) experiments (previously seen in `a40` and `add`
     enrollments). Inspecting the binary confirms this flag skips `/api/claude_cli/bootstrap` (`0`
     non-empty `atis` IDs across `1,194` subsequent Opus sessions / `23,429` `atis-latch` records
     through Dec 21) and disables GrowthBook evaluation—ignoring the frozen `~/.claude.json` disk
     cache unless `CLAUDE_CODE_GB_DISK_CACHE_WHEN_TELEMETRY_OFF=1` is set.
   - Same-version `v2.1.321` transcripts from before vs. after the flag prove that reverting
     GrowthBook flags to built-in code defaults—not upgrading `v2.1.319` → `v2.1.322`—caused
     the overnight switch between Nov 9 (`718/718` requests with `inline-tools-2026-09-15`) and
     Nov 10 (`0/1,170`): Regime `B` ended immediately, `inline-tools-2026-09-15`
     (`tengu_brisk_meadow`), `advisor-tool-2026-03-01`, and `message-threads-2026-08-12`
     dropped, `tool-provenance-2026-10-26` (`tengu_snappy_noodle`) turned on, and
     GrowthBook-gated prompt sections (`<pasted_content>` guidance in block 1;
     `tengu_ultrareview_awareness` and `EndConversation` text in block 2) disappeared. Request
     `params` (`model`, `max_tokens: 128000`, `thinking: {type: adaptive, display: updates}`,
     `context_management`, `output_config: {effort: high}`) did not change.
   - `C` (`v2.1.321`–`v2.1.327`, Nov 10–18, `n = 8,512`) ran with the shorter block 1 (`1,229`
     chars); `D` (`v2.1.328`–`v2.1.332`, Nov 19–30, `n = 16,071`) restored block 1 to `2,025`
     chars once `<pasted_content>` became default-on in code and added a privacy notice, while
     the GrowthBook-gated betas remained off.
4. **`E1`–`E3` (Dec 1 `11:27 UTC` – Dec 21, `v2.1.333`–`v2.1.353`, `n = 21,829`):** The user
   added a `## Length` conciseness section to `~/.claude/CLAUDE.md` on Dec 1 (after
   position-holding rules on Nov 23 and scope/assumption rules on Nov 27). Across Dec 7–21
   (`v2.1.339`–`v2.1.353`), `api-request` params remained identical (`thinking: {type: adaptive,
   display: updates}`, `max_tokens: 128000`, `tool-provenance-2026-10-26` on), with only
   `message-threads-2026-08-12` reappearing on `1,338` late-Dec requests. Separately,
   `effort=xhigh` appeared on `207` interactive Opus messages (median thinking `199`, mean
   `1,051`).

### Controlled deltas across regimes

Differences vs. normal early baseline `A` (project + `log1p(ctx)` + `log1p(prompt_chars)` FE,
session-clustered SEs; `*` $p < 0.05$, `**` $p < 0.01$, `***` $p < 0.001$):

| Outcome (interactive `effort=high`) | `B` (long A/B) | `C` (Nov 10–18) | `D` (Nov 19–30) | `E1` (Dec 1–6) | `E2` (Dec 7–14) | `E3` (Dec 15–21) |
|---|---:|---:|---:|---:|---:|---:|
| `P(think == 0)` all turns | `+0.014` | **`+0.043***`** | **`+0.027**`** | **`+0.038***`** | **`+0.039***`** | **`+0.064***`** |
| `P(think == 0)` `tool_use` | `+0.012` | **`+0.043***`** | **`+0.028**`** | **`+0.033***`** | **`+0.032**`** | **`+0.065***`** |
| `P(think == 0)` `end_turn` | `+0.022` | `+0.034` | `+0.009` | **`+0.083***`** | **`+0.085***`** | **`+0.060**`** |
| `log(think \| think > 0)` all | `-0.090**` | **`-0.103***`** | `-0.080*` | **`-0.171***`** | `-0.073*` | **`-0.153***`** |
| `log(think \| think > 0)` 1st after user | `-0.018` | `-0.132*` | `-0.151*` | **`-0.255***`** | `-0.086` | `-0.156*` |
| `log(think \| think > 0)` silent `tool_use` | `-0.072` | `-0.090*` | **`-0.158***`** | **`-0.266***`** | **`-0.155***`** | **`-0.227***`** |
| `P(think > 500)` (base `16.3%`) | `-0.022**` | **`-0.037***`** | `-0.020*` | **`-0.044***`** | **`-0.024**`** | **`-0.048***`** |
| `P(think > 1000)` (base `7.9%`) | `-0.007` | **`-0.018***`** | **`-0.014**`** | **`-0.019***`** | `-0.013*` | **`-0.026***`** |
| `P(text > 0)` on `tool_use` | `+0.084***` | `-0.024` | **`-0.076***`** | **`-0.085***`** | **`-0.111***`** | **`-0.088***`** |
| `log1p(text)` on `end_turn` | `-0.376***` | `-0.213**` | `-0.122*` | **`-0.437***`** | **`-0.369***`** | **`-0.384***`** |

### Within-December stability (`Dec 1 – Dec 21`, `n = 21,841`)

Isolating the post-`## Length` period (with project, `tool_use`, `log1p(ctx)`, and
`log1p(prompt_chars)` fixed effects, session-clustered SEs) checks for any recent drift or Dec 15
step without confounding from the Nov 10 / Dec 1 harness and `CLAUDE.md` changes:

| Outcome (Dec 1 – Dec 21) | Linear drift / 30d | Step at Dec 15 |
|---|---:|---:|
| `P(think == 0)` | `+0.0384` ($p = 0.199$) | `+0.0152` ($p = 0.212$) |
| `log(think \| think > 0)` | `+0.0372` ($p = 0.627$) | `-0.0219` ($p = 0.443$) |
| `P(think > 500)` | `-0.0073` ($p = 0.704$) | `-0.0107` ($p = 0.165$) |
| `log1p(end_turn_chars)` | **`+0.2916`** ($p = 0.017$) | `+0.0631` ($p = 0.265$) |
| `log1p(non_think_out)` | `-0.0616` ($p = 0.362$) | `-0.0262` ($p = 0.377$) |

Scanning every candidate step date from `2026-12-11` to `2026-12-20` yields `p > 0.07` on both
`P(think == 0)` and `log(think | >0)` for every date except `2026-12-20`, where `P(think == 0)`
ticks up `+0.0389` (raw $p = 0.031$, Bonferroni $p = 0.31$ across 10 correlated daily tests;
conditional thinking length `log(think | >0)` is flat at `-0.0398`, $p = 0.408$). That 2-day
window (`Dec 20–21`, `n = 2,346`) is too short to distinguish task mix from a tiny shift and is
worth watching if it persists, though `E3` (`Dec 15–21`) as a whole sits at the same conditional
thinking depth (`-0.153` vs `-0.171`), deep-thinking share (`-0.048` vs `-0.044`), and reply
length (`-0.384` vs `-0.437`) as `E1` (`Dec 1–6`).

### Interpretation

- **Mid-loop chatter (`P(text > 0)` on `tool_use`):** Regime `B`'s `+8.4pp` surge came from
  its explicit plan/progress-update instruction, which ended when
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` disabled GrowthBook on Nov 9. Relative to
  baseline `A`, mid-loop chatter dipped only slightly in `C` (`-2.4pp`, non-significant) before
  falling further in `D`–`E3` (`-7.6pp` to `-11.1pp`) after `v2.1.328` and later `CLAUDE.md`
  additions.
- **Dec 1 verbosity and thinking drop:** Explained by the user's `## Length` rule in
  `CLAUDE.md` (first appearing at `2026-12-01T11:27Z`, reaching 100% of sessions on Dec 2), with
  no further step or downward trend across Dec 1–21.
- **Nov 10 thinking drop:** Remains even on silent `tool_use` turns (`text == 0`), on first
  turns after user prompts, and after block-1 prompt length was restored on Nov 19 (`D`).
  Because the discrete step aligns to the exact hour of enabling
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` (confirmed on `v2.1.321`), switching from
  GrowthBook-rolled-out defaults and `client_data` to built-in code defaults is the primary
  candidate cause—not a `v2.1.319` → `v2.1.322` upgrade or Opus nerf (see Limits). Either way,
  the reduced thinking budget did not degrade observed coding outcomes, error rates, or
  friction.

### Other cohorts

- **Opus subagents (`n = 2,689`):** Too sparse and task-heterogeneous across weeks to separate
  time trends from task mix.

## Limits

- **Missing first 10 days:** Transcripts from `2026-10-03` to `2026-10-12` were pruned before
  `cleanupPeriodDays: 365` was enabled, so changes before Oct 13 cannot be measured.
- **No controlled benchmark:** Real-world work shifts in task mix over time; project, context,
  and prompt-length fixed effects control for coarse workload shifts, not within-project task
  difficulty.
- **Redacted reasoning text:** Only thinking *token counts* are observable, not the quality or
  structure of the reasoning inside thinking blocks.
- **One-way flag toggle on Nov 9:** Same-version `v2.1.321` sessions isolate the Nov 10
  beta/prompt switch to enabling `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, but because
  the flag stayed on continuously afterward, observational logs cannot strictly separate its
  effect on adaptive thinking from any hypothetical same-day server-side change without
  toggling the flag back.

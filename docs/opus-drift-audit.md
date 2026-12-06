# Opus 5.5 Drift Audit (2026-10-13 to 2026-12-06)

A one-off audit (2026-12-06, not a CLI subcommand) of whether `claude-opus-5-5` degraded in
quota accounting, task quality, or reasoning behavior across two months of Claude Code usage,
separating Claude Code harness and user-config changes from model behavior.

**Summary verdict:**

- **Usage limits and quota:** No nerf. Five-hour hit budgets (Oct 15–Nov 30), five-hour
  rate-limit log residuals (Nov 12–Dec 6), and the 7-day-to-5-hour ratio are all flat within
  about ±1–2% ($p > 0.39$ on every trend test).
- **Task quality, reliability, output integrity, and coding rigor:** No degradation quantitatively
  or in a qualitative audit of paired early-vs-late and high-friction sessions. User pushback,
  interrupts, apologies, `Bash` errors, edit churn, post-edit test runs, and steps/tools per
  prompt are all flat; `Edit` error rate improved (`-1.60pp/30d`, $p = 0.0099$). A full-corpus
  output-integrity scan (`15.69M` characters) found zero garbled text, script switches,
  repetition loops, stutters, or `max_tokens` truncations (only one hallucinated
  `<system-reminder>` tag on Nov 13 and one inline mid-sentence self-correction on Nov 26); a
  Nov 23 jump in explicit `Correction:` / reversal notices comes from adding position-holding
  rules to `CLAUDE.md` that day.
- **Thinking depth and verbosity:** Two sharp downward steps and zero gradual drift:
  1. **2026-11-10 (following `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` at `2026-11-09 22:37 UTC`):**
     Thinking tokens stepped down `~12–18%` per message (`~25%` per prompt), deep-reasoning
     turns (`>500` thinking tokens) fell `~22–26%` relative to baseline, and zero-thinking
     turns rose `+4pp`. Same-version `v2.1.321` transcripts confirm that enabling this flag
     (skipping `/api/claude_cli/bootstrap` `client_data`/`atis` and disabling GrowthBook
     feature flags—including the disk cache—so flags/betas reverted to built-in code defaults)
     caused the overnight beta and system-prompt switch, making the client flag toggle the
     primary candidate cause rather than a version upgrade or model nerf (though observational
     logs cannot strictly rule out a simultaneous server-side change without unsetting the flag).
  2. **2026-12-01 (`11:27 UTC`):** A second drop in reply length and thinking depth aligned
     with adding a conciseness section (`## Length`) to the user's `~/.claude/CLAUDE.md`.

## Data and method

Measured on one user's **Claude Pro** accounts, matching the dataset behind [`README.md`](../README.md).
No message text, personal project names, or transcript excerpts are stored in this repository.

- **Transcripts:** `2,223` JSONL files covering `2026-10-13` to `2026-12-06` (`2026-10-03` to
  `2026-10-12` were pruned before `cleanupPeriodDays: 365` was enabled). Globally deduplicated
  by `message.id` (merging streaming content blocks and taking final/max `usage`) and user
  `uuid` (preventing `--resume` double-counting): **`66,084` `claude-opus-5-5` messages**
  (`64,462` interactive main-thread, `1,619` subagent, `3` headless; temporary `/tmp/*` test
  directories excluded).
- **Behavioral cohort:** Interactive main-thread Opus sessions with `effort=high` or
  pre-`api-request` logging (`64,184` messages across regimes, excluding `143` `effort=xhigh`,
  `3` `effort=low`, and `132` unmatched messages). Subagents and headless runs are checked
  separately.
- **Thinking signal:** Signed thinking text is redacted in transcripts; exact thinking counts
  come from `message.usage.output_tokens_details.thinking_tokens`, which is logged across the
  full Oct 13–Dec 6 span.
- **Statistical controls:** Regressions include project fixed effects, `log1p(context_tokens)`,
  and `log1p(prompt_chars)` (plus `stop_reason` in joint trend/step models), with standard
  errors clustered by session. Pushback detection excludes auto-compaction continuation
  summaries (`isCompactSummary` / continuation prefix) and strips `<pasted_content>` blocks,
  because the 2026-10-27 switch to a 200K compaction window tripled continuation summaries and
  otherwise creates a spurious pushback spike.
- **Output-integrity scan:** Swept all `2,235` transcripts through Dec 6 (`66,369` deduplicated
  `claude-opus-5-5` messages, `23,547` text-bearing, `15.69M` output characters) for encoding or
  control glitches, mojibake, unexpected foreign scripts absent from session user/tool input,
  leaked system/XML tags, repetition loops, double-word stutters, malformed prose tokens,
  `max_tokens` truncations, unclosed code fences, corrupted `Write`/`Edit` inputs, inline
  mid-sentence self-corrections, and explicit prior-claim reversal notices. Every regex hit was
  manually inspected to filter out markdown layout, code/LaTeX, proper nouns, and discussions of
  encoding or bugs.
- **Quota data:** In-memory merge of `store.json.gz` with Dec 3–6 transcripts and the full
  status-line `rate-limits.tsv` (`75,883` requests, `169` hits, `11,730` rate-limit lines,
  `2026-11-12` to `2026-12-06`), evaluated with [`fit.py`](../src/cc_compact_tuning/fit.py) and
  [`fit_log.py`](../src/cc_compact_tuning/fit_log.py).

## 1. Usage limits and quota

### 5-hour hit windows (`fit.py`, Oct 15 – Nov 30)

`35` clean hit windows out of `42` (`18` with Opus share ≥ 90%). Full-period fit: budget
`9.99M` input units, `read = 0.0326`, `out = 7.53`, `sonnet = 1.81`, `fable = 2.00`,
`rms = 2.95%`.

- **All clean hits (`n = 35`):** Spearman $\rho = +0.148$ ($p = 0.396$); log-linear slope
  `-0.08%` per 30 days ($p = 0.948$).
- **Opus ≥ 90% hits (`n = 18`):** Spearman $\rho = -0.077$ ($p = 0.760$); log-linear slope
  `-0.45%` per 30 days ($p = 0.640$).
- **Joint time-slope fit:** budget drift `-0.16%` per 30 days (`rms` unchanged at `2.95%`).
  Strongest step changepoint (`2026-10-31`, `9` vs `9` windows): `-1.19%`, $t = +1.32$,
  raw $p = 0.220$.

| Week (Mon) | Opus ≥ 90% hits | Mean rel. budget (`1.00` = avg) | Range |
|---|---:|---:|---|
| 2026-10-12 | 3 | 1.002 | 0.998–1.005 |
| 2026-10-19 | 2 | 1.007 | 1.005–1.009 |
| 2026-10-26 | 5 | 1.011 | 0.999–1.017 |
| 2026-11-02 | 2 | 0.995 | 0.992–0.998 |
| 2026-11-09 | 1 | 0.986 | 0.986 |
| 2026-11-16 | 2 | 0.967 | 0.942–0.991 |
| 2026-11-23 | 3 | 1.020 | 1.005–1.042 |

### 5-hour rate-limit log (`fit_log.py`, Nov 12 – Dec 6)

`97` whole windows (`53` with Opus share ≥ 85%). Full-period fit: budget `10.42M` input units,
`cw5 = 2.03`, `read = 0.0369`, `out = 8.02`, `sonnet = 1.38`, `rms = 3.01pp`,
`median |error| = 0.68pp`.

- **Opus ≥ 85% `pred / obs` (`< 1` means tighter limit, `n = 53`):** Spearman $\rho = +0.034$
  ($p = 0.812$); log-linear slope `+2.51%` per 30 days ($p = 0.399$).
- **Weekly medians (`pred / obs`):** `wk 11-09: 1.015` (`n = 1`), `wk 11-16: 0.998`
  (`n = 22`, IQR `0.985–1.002`), `wk 11-23: 1.001` (`n = 23`, IQR `0.994–1.008`),
  `wk 11-30: 0.992` (`n = 7`, IQR `0.989–0.997`).
- **Latest Opus ≥ 90% windows (Dec 4–6):** Every clean window matches full-period weights
  within `1pp`: `55.0%` vs `54.6%`, `35.0%` vs `34.6%`, `83.0%` vs `82.1%`, and `97.0%` vs
  `97.2%` (Dec 6 00:28).
- **Large residuals in Dec:** Two windows drive `rms` from `~2pp` to `3.01pp`: Dec 4 15:26
  (`obs = 93.0%`, `pred = 115.3%`, `rel = 1.240`, `opus = 0.98`, i.e. *higher* apparent
  capacity) and Dec 3 00:35 (`obs = 93.0%`, `pred = 82.9%`, `opus = 0.01`, the Dec 2
  controlled Haiku >100K test window documented in [`README.md`](../README.md)).

### 7-day weekly limit (`n = 98`, Nov 12 – Dec 6)

Pooled `5h%` per `1%` of the 7-day limit is flat across all four weeks: `7.61` (`wk 11-09`,
`n = 25`), `7.52` (`wk 11-16`, `n = 28`), `7.86` (`wk 11-23`, `n = 27`), `7.48` (`wk 11-30`,
`n = 18`). Client-side `tengu_amber_tally` credits (`10,000` credits/5h on Pro, `1,833`
credits/MTok for `claude-opus-5-5`) were also unchanged across `~/.claude.json` backups.

## 2. Quality, tool reliability, and coding rigor

### Friction and error trends

Project fixed-effects linear trends (interactive `effort=high`/pre-API, session-clustered SEs):

| Metric | Sample | Slope / 30d | $z$ | $p$ | Weekly range |
|---|---:|---:|---:|---:|---|
| Clean user pushback rate | 5,751 follow-ups | `-0.52pp` | `-0.82` | `0.415` | `2.62%–5.65%` |
| User interrupt rate | 7,326 prompts | `+0.21pp` | `+0.53` | `0.599` | `0.88%–2.74%` |
| Assistant apology rate | 64,292 msgs | `-0.08pp` | `-1.44` | `0.151` | `0.09%–0.19%` |
| All tool error rate | 65,311 calls | `-0.33pp` | `-1.53` | `0.127` | `1.26%–3.07%` |
| `Bash` error rate | 49,978 calls | `-0.33pp` | `-1.34` | `0.179` | — |
| `Edit` error rate | 2,638 calls | **`-1.60pp`** | **`-2.58`** | **`0.0099`** | `2.48%–3.56%` (Oct) → `0.00%–0.18%` (Nov–Dec) |

### Coding rigor and per-prompt effort

- **Edit churn and verification (`1,066` edit turns across 8 weeks):** Flat. Edits per edited
  file ranged `1.33–2.04` (`2.04` in wk Oct 12, `1.44` in wk Nov 30); same-file re-edit rate
  ranged `29.4%–43.9%` (`38.7%` Oct 12, `32.9%` Nov 30); post-edit test/check execution ranged
  `24.3%–47.9%` (`47.9%` Oct 12, `38.2%` Nov 30).
- **Per-human-prompt tool willingness (`n = 7,072` prompts, project + `log1p(prompt_chars)` FE,
  session-clustered SEs, vs pre-Nov 10 baseline):**

| Per-prompt metric | Baseline (pre-Nov 10) | Nov 10–30 | Dec 1–6 |
|---|---:|---:|---:|
| `P(0 tools / memory-only)` | `0.188` | `+0.032` ($p = 0.212$) | `+0.065` ($p = 0.049$) |
| `log1p(tools / prompt)` | `1.567` | `-0.023` ($p = 0.710$) | `-0.123` ($p = 0.141$) |
| `log1p(steps / prompt)` | `1.779` | `+0.003` ($p = 0.947$) | `-0.048` ($p = 0.432$) |
| `P(Skill invoked)` | `0.029` | `-0.000` ($p = 0.994$) | `+0.016` ($p = 0.168$) |
| `P(web / search tool used)` | `0.111` | `-0.003` ($p = 0.853$) | **`-0.082`** ($p = 0.0007$) |
| `log1p(total thinking / prompt)` | `6.595` | **`-0.294`** ($p = 0.00066$) | **`-0.449`** ($p = 0.00012$) |

The Dec 1–6 drop in web/search calls coincides with a Nov 29 user edit to the shopping-research
skill explicitly reducing search calls, and more follow-up Q&A turns in that week.

### Output integrity and self-corrections

Across all `66,369` deduplicated Opus messages (`23,547` text-bearing, `15.69M` characters across
`2,235` transcripts through Dec 6), manual verification of every automated hit shows no garbled
output or token-corruption drift:

| Check | Real glitches | Notes |
|---|---:|---|
| Control chars / `\ufffd` / mojibake / combining bursts | `0` | `2` `\ufffd` matches (Nov 16, Nov 22) explained terminal/VM encoding |
| Unexpected script switch (absent from session input) | `0` | `0` in prose; `3` in `Write` calls were intentional i18n/bidi unit tests |
| Repetition loops (n-gram, repeated lines, triple words, 4+ char runs) | `0` | `10` hits were markdown tables/lists after stripping inline code |
| Double-word stutters (`the the`, `is is`, etc.) | `0` | All `41` hits were heading→paragraph starts, proper nouns, or valid phrases |
| Glued tokens, consonant runs, mid-word symbol/casing glitches | `0` | All hits were emails, LaTeX, camelCase identifiers, or brand names |
| Truncations (`max_tokens`), unclosed fences, empty `end_turn` | `0` | `refusal`: `3` total (`2` pre-Nov 10, `1` Nov 23, `0` Dec 1–6) |
| User prompts mentioning garbling, gibberish, loops, or truncation | `0` | All `20` matches referenced project code, slides, or pasted text |
| Leaked harness/system tags (`<\|…\|>`, `<antml:…>`, `<system-reminder>`) | `1` | Nov 13: emitted a fabricated `<system-reminder>` background-task completion tag 1s after starting a background poll, acted on it prematurely, then immediately caught and reverted the local action |

Self-correction patterns split cleanly between mid-sentence stumbles (flat/absent) and deliberate
prior-claim reversal notices (driven by `CLAUDE.md`):

- **Inline mid-sentence stumbles** (`... correction:`, `wait, no`, `scratch that`, `actually, no`):
  `1` genuine instance across `15.69M` characters (a command-name slip immediately corrected
  inline on Nov 26), with no trend over time.
- **Explicit prior-claim `Correction:` / reversal notices:** Flat through Nov 22, then jumped
  ~6–10× starting **2026-11-23**, the exact day `## Holding and changing positions` was added to
  `~/.claude/CLAUDE.md` (instructing explicit `"I said X earlier; I now think Y because Z"`
  reversals):

| Period | Reversal / `Correction:` notices | Output chars | Rate / 1M chars |
|---|---:|---:|---:|
| Oct 13 – Nov 9 | 31 | 8.42M | `3.68` |
| Nov 10 – Nov 22 | 7 | 3.62M | `1.93` |
| Nov 23 – Nov 30 | 59 | 2.73M | `21.59` |
| Dec 1 – Dec 6 | 13 | 0.92M | `14.18` |

### Qualitative session audit

Eighteen transcripts were read end-to-end: paired early (Oct 14–Nov 3) vs. late (Nov 22–Dec 5)
sessions on four recurring workspaces (two software repositories, a skills repository, and a
personal knowledge base), plus every session flagged by a scan for explicit user complaints
about skipped searches, skipped skills, or laziness.

- **Software engineering and debugging:** Late (Dec 4–5) multi-step feature, code-review, and
  cross-layer debugging sessions matched early (Oct 30–Nov 3) ones on root-causing, auditing
  subagent findings and dropping false positives, diagnosing CI test races/flakes, writing
  regression specs, and revising claims when challenged.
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
reveals four distinct harness/config shifts across `v2.1.296`–`v2.1.337`:

1. **`A` (Oct 14 – Nov 9, normal prompt, `n = 22,384`):** Baseline system prompt (`block 1 = 2,025`
   chars) with `inline-tools-2026-09-15`, `advisor-tool-2026-03-01`, and
   `message-threads-2026-08-12`. Thinking was stable within `A`: `th0%` `25.9%` (Oct 14–18),
   `27.6%` (Oct 19–25), `29.8%` (Oct 26–Nov 1), `26.0%` (Nov 2–9); median thinking `104`, `86`,
   `84`, `108`.
2. **`B` (Oct 26 – Nov 9, long-prompt A/B test, `n = 10,968`):** A GrowthBook-gated ~15K-char
   XML system prompt (`v2.1.310`–`v2.1.319`, `block 1 = 2,876` chars) that explicitly instructed
   the assistant to announce its plan before the first tool call and give brief progress updates
   while working—driving the `+8.7pp` jump in mid-loop text attached to tool calls. That
   instruction appeared only in `B`, not in normal baseline `A`.
3. **`C` → `D` (Nov 9 `22:37 UTC` flag toggle, then `v2.1.328` on Nov 19):**
   - At `2026-11-09 22:37 UTC`, the user set `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` to
     opt out of server-side `atis` (`x-cc-atis`) experiments (previously seen in `a40` and `add`
     enrollments). Inspecting the `v2.1.337` binary confirms this flag skips
     `/api/claude_cli/bootstrap` (`0` non-empty `atis` IDs across `1,244` subsequent sessions /
     `18,616` `atis-latch` records) and disables GrowthBook evaluation—ignoring the frozen
     `~/.claude.json` disk cache unless `CLAUDE_CODE_GB_DISK_CACHE_WHEN_TELEMETRY_OFF=1` is set.
   - Same-version `v2.1.321` transcripts from before vs. after the flag prove that reverting
     GrowthBook flags to built-in code defaults—not upgrading `v2.1.319` → `v2.1.322`—caused
     the overnight switch between Nov 9 (`718/718` requests with `inline-tools-2026-09-15`) and
     Nov 10 (`0/1,170`): Regime `B` ended immediately, `inline-tools-2026-09-15`
     (`tengu_brisk_meadow`), `advisor-tool-2026-03-01`, and `message-threads-2026-08-12`
     dropped, `tool-provenance-2026-10-26` (`tengu_snappy_noodle`) turned on, and
     GrowthBook-gated prompt sections (`<pasted_content>` guidance in block 1;
     `tengu_ultrareview_awareness` and `EndConversation` text in block 2) disappeared. Request
     `params` (`model`, `max_tokens`, `thinking: {type: adaptive, display: updates}`,
     `context_management`, `output_config: {effort: high}`) did not change.
   - `C` (`v2.1.321`–`v2.1.327`, Nov 10–18, `n = 8,487`) ran with the shorter block 1 (`1,229`
     chars); `D` (`v2.1.328`–`v2.1.332`, Nov 19–30, `n = 15,479`) restored block 1 to `2,025`
     chars once `<pasted_content>` became default-on in code and added a privacy notice, while
     the GrowthBook-gated betas remained off.
4. **`E` (Dec 1 `11:27 UTC` – Dec 6, `n = 3,865`):** The user added a `## Length` conciseness
   section to `~/.claude/CLAUDE.md` (following position-holding rules on Nov 23—which drove the
   explicit reversal-notice step in Section 2—and scope/assumption rules on Nov 27). Separately,
   `effort=xhigh` appeared on `133` interactive Opus messages in Dec 1–6 (median thinking `300`,
   mean `1,152` vs `high` median `78`, mean `304`).

### Controlled deltas across regimes

Differences vs. normal early baseline `A` (project + `log1p(ctx)` + `log1p(prompt_chars)` FE,
session-clustered SEs; `*` $p < 0.05$, `**` $p < 0.01$, `***` $p < 0.001$):

| Outcome (interactive `effort=high`) | `B` (long A/B) | `C` (Nov 10–18) | `D` (Nov 19–30) | `E` (Dec 1–6, `## Length`) |
|---|---:|---:|---:|---:|
| `P(think == 0)` all turns | `+0.012` | **`+0.047***`** | **`+0.039***`** | **`+0.044***`** |
| `P(think == 0)` `tool_use` | `+0.014` | **`+0.047***`** | **`+0.039***`** | **`+0.036**`** |
| `P(think == 0)` `end_turn` | `-0.014` | `+0.043*` | `+0.031` | **`+0.091***`** |
| `log(think \| think > 0)` all | `-0.089**` | **`-0.122***`** | **`-0.134***`** | **`-0.207***`** |
| `log(think \| think > 0)` 1st after user | `+0.062` | **`-0.194***`** | **`-0.199**`** | **`-0.405***`** |
| `log(think \| think > 0)` silent `tool_use` | `-0.071` | **`-0.100**`** | **`-0.198***`** | **`-0.272***`** |
| `P(think > 500)` (base `16.5%`) | `-0.022*` | **`-0.043***`** | **`-0.037***`** | **`-0.058***`** |
| `P(think > 1000)` (base `~8.3%`) | `-0.007` | **`-0.021***`** | **`-0.022***`** | **`-0.024***`** |
| `P(text > 0)` on `tool_use` | `+0.087***` | `-0.024` | **`-0.078***`** | **`-0.077***`** |
| `log1p(text)` on `end_turn` | `-0.289**` | `-0.256***` | `-0.223***` | **`-0.540***`** |

### Joint trend-plus-step decomposition

Fitting `slope / 30d + step@Nov9 + step@Dec1` simultaneously (with project, `stop_reason`,
`log1p(ctx)`, and `log1p(prompt_chars)` fixed effects, session-clustered SEs) confirms discrete
steps rather than continuous decay:

| Outcome | Linear drift / 30d | Step at Nov 10 | Step at Dec 1 |
|---|---:|---:|---:|
| `P(think == 0)` | `-0.0015` ($p = 0.907$) | **`+0.0409`** ($p = 0.00046$) | `+0.0022` ($p = 0.845$) |
| `log(think \| think > 0)` | `+0.0700` ($p = 0.198$) | **`-0.1327`** ($p = 0.0081$) | **`-0.1180`** ($p = 0.0089$) |
| `P(think > 500)` | `+0.0175` ($p = 0.174$) | **`-0.0396`** ($p = 0.00065$) | **`-0.0297`** ($p = 0.0058$) |
| `log1p(end_turn_chars)` | `-0.2370` ($p = 0.0133$) | `+0.0571` ($p = 0.554$) | **`-0.2025`** ($p = 0.0033$) |
| `log1p(non_think_out)` | `+0.0625` ($p = 0.182$) | **`-0.1398`** ($p = 0.00076$) | **`-0.1278`** ($p = 7.7 \times 10^{-5}$) |

On shared projects active both before and after Nov 10 (residualized against the pre-Nov 10
Regime-A baseline for project, context, and tool-use), daily zero-thinking residuals jumped
immediately on `2026-11-10` (`+0.047`) and stayed positive on **25 of 26 days** through
`2026-12-05`.

### Interpretation

- **Mid-loop chatter (`P(text > 0)` on `tool_use`):** Regime `B`'s `+8.7pp` surge came from
  its explicit plan/progress-update instruction, which ended when
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` disabled GrowthBook on Nov 9. Relative to
  baseline `A`, mid-loop chatter dipped only slightly in `C` (`-2.4pp`, non-significant) before
  falling further in `D` (`-7.8pp`) after `v2.1.328` and later `CLAUDE.md` additions.
- **Dec 1 verbosity and thinking drop:** Explained by the user's `## Length` rule in
  `CLAUDE.md` (first appearing at `2026-12-01T11:27Z`, reaching 100% of sessions on Dec 2).
- **Nov 10 thinking drop:** Remains even on silent `tool_use` turns (`text == 0`), on first
  turns after user prompts, and after block-1 prompt length was restored on Nov 19 (`D`).
  Because the discrete step aligns to the exact hour of enabling
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` (confirmed on `v2.1.321`), switching from
  GrowthBook-rolled-out defaults and `client_data` (dropping `inline-tools-2026-09-15`,
  `advisor-tool-2026-03-01`, and `message-threads-2026-08-12`; enabling
  `tool-provenance-2026-10-26`) to built-in code defaults is the primary candidate cause—not a
  `v2.1.319` → `v2.1.322` upgrade or Opus nerf. Because the flag stayed enabled afterward,
  observational transcripts still cannot strictly rule out a simultaneous server-side retune
  without re-testing with the flag unset. Either way, the reduced thinking budget did not
  degrade observed coding outcomes, error rates, or friction.

### Other cohorts

- **Opus subagents (`n = 1,619`):** Too sparse and task-heterogeneous across weeks (`6`–`630`
  messages/week) to separate time trends from task mix.
- **Headless Opus (`n = 3`):** All three messages fell in a single week (Nov 9).

## Limits

- **Missing first 10 days:** Transcripts from `2026-10-03` to `2026-10-12` were pruned before
  collection, so changes before Oct 13 cannot be measured.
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

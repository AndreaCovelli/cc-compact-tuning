# cc-compact-tuning

Fits how a Claude subscription's usage limits weigh each kind of token, using Claude Code
transcripts, then replays real sessions to find the auto-compact window that uses the least
of the limit.

> **Unofficial, and fragile by nature.** This reads Claude Code's local transcript files and
> the status line's rate-limit fields, neither of which Anthropic documents or promises to keep
> stable. How the usage limits weigh tokens is not published either: the weights here are
> estimates fitted to one user's Claude Pro and Team accounts, and Anthropic can change them without notice (they
> have changed before). A Claude Code update can change the transcript format and break
> `collect`, and a change in limit accounting makes old fits stale. Treat the results as a
> measurement of your own usage at the time, not as a specification. Not affiliated with or
> endorsed by Anthropic.

## Usage

Install [mise](https://mise.jdx.dev), set up the rate-limit logger (next section), then:

```sh
mise install                  # pinned Python, uv and actionlint from mise.toml / mise.lock
mise run setup                # uv sync --locked
mise run collect              # merge ~/.claude/projects and the rate-limit log into the store
uv run --locked cc-compact-tuning windows             # 5-hour windows that ended in a limit hit
uv run --locked cc-compact-tuning fit --bootstrap 1000   # weights from those windows
uv run --locked cc-compact-tuning replay              # compaction cost, trigger replay, optimum
uv run --locked cc-compact-tuning replay --weights 1 1.25 2 0.05 5   # with other weights
uv run --locked cc-compact-tuning replay --model fable   # priced as fable, sonnet or haiku
uv run --locked cc-compact-tuning replay --idle-threshold 130000   # your CLAUDE_CODE_IDLE_COMPACT_MIN_TOKENS
uv run --locked cc-compact-tuning fit-log             # weights from the status line's rate-limit log
uv run --locked cc-compact-tuning fit-log --synthetic # check that fit on a log made from known weights
```

`fit` and `fit-log` save their bootstraps to the data directory, and `replay` prefers
`bootstrap_log.npz` when present (falling back to `bootstrap.npy`).

Paths come from the environment and default to:

| Variable | Default |
|---|---|
| `CC_TUNING_PROJECTS_DIR` | `~/.claude/projects` |
| `CC_TUNING_DATA_DIR` | `~/.local/share/cc-compact-tuning` (store and bootstraps) |
| `CC_TUNING_RATE_LOG` | `~/.local/state/claude-statusline/rate-limits.tsv` |

## Rate-limit log

`fit-log`, the main fit, needs a log of the usage-limit percentages that Claude Code passes to
the status line (`rate_limits` in its JSON, present for Pro and Max accounts).
[`statusline/rate-limit-log.sh`](statusline/rate-limit-log.sh) writes it. It needs bash and
`jq`. Set it as the status line in `~/.claude/settings.json`, alone:

```json
"statusLine": { "type": "command", "command": "~/src/cc-compact-tuning/statusline/rate-limit-log.sh" }
```

or in front of an existing status line command, which gets the same input:

```json
"statusLine": { "type": "command", "command": "~/src/cc-compact-tuning/statusline/rate-limit-log.sh ~/.claude/statusline.sh" }
```

It appends to `CC_TUNING_RATE_LOG` (default `~/.local/state/claude-statusline/rate-limits.tsv`):
time, session, model, 5h % and reset, 7d % and reset, plan.

- **When it writes:** only when a session's own numbers change, so an idle session showing
  another account's numbers stays quiet. Only interactive sessions refresh the status line, so
  headless `claude -p` runs are not logged (`fit-log` still counts their tokens when one account
  is active).
- **Pruning:** past 150 000 lines the log is cut to its last 100 000. Run `collect` regularly
  (the timer below does) so it saves the older lines first. Per-session state older than a week
  is deleted; it only holds the session's last line, which is already in the log.
- **Fitting:** `fit-log` extracts whole-window observations per `(5h reset, 7d reset)` account,
  attributing overlapping accounts by `(session, timestamp)` and preserving single-account
  headless (`claude -p`) usage, which pins down `cw5`, Opus weights, Sonnet, and Fable's own
  weights without single-window leverage issues.
- **Plan:** `subscriptionType/rateLimitTier` from `~/.claude/.credentials.json` (e.g.
  `pro/default_claude_ai`, `team/default_raven`; empty on macOS, where credentials are in the
  Keychain). It is the latest login's, which sessions started before a switch don't use, so a 7d
  account gets the plan most of its lines carry. Lines logged before this column have none: map
  their 7d accounts in `plans.json` in the data directory (`{"<7d reset>": "<plan>"}`, which also
  overrides the logged plan); accounts with neither count as Pro.
- **Fragile:** the `rate_limits` fields are undocumented; a Claude Code update can change or
  remove them.

## Development

```sh
mise install && mise run check   # ruff lint and format check, pytest, actionlint, gitleaks
mise run format                  # ruff format
mise tasks ls                    # every task
```

Without mise, the same checks with uv:

```sh
uv sync --locked
uv run --locked ruff check . && uv run --locked ruff format --check .
uv run --locked pytest
```

Change dependencies with `uv add` / `uv remove`, and tool versions in `mise.toml`
followed by `mise lock`. Never edit `uv.lock` or `mise.lock` by hand.

## Keeping the data

Claude Code deletes transcripts older than `cleanupPeriodDays`, which is 30 by default; raising
it (e.g. `"cleanupPeriodDays": 365` in `~/.claude/settings.json`) keeps them longer. `collect` saves what the analysis needs into
`~/.local/share/cc-compact-tuning/store.json.gz`, so
nothing is lost when a transcript goes. That is per-request token counts, compactions,
limit hits, logins, cost-state records and the rate-limit log. It comes to about 3.9 MB
for 83K requests. Tool output and message text are not kept.

A systemd user timer runs `mise run collect` daily:

```sh
ln -sf ~/src/cc-compact-tuning/systemd/cc-compact-tuning-collect.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now cc-compact-tuning-collect.timer
```

`WorkingDirectory` in the service assumes the clone is at `~/src/cc-compact-tuning`; edit it if
yours is elsewhere. The data directory is outside the repository: it holds your own usage.

## Method

- **Requests.** Deduplicated by message id across all transcripts, subagents included. Both
  first-chunk (`t`) and last-chunk (`t_end`) timestamps are stored. A request on another model
  is converted to Opus-equivalent tokens per category using API list prices in `windows`/`fit`,
  while `fit-log` fits Fable directly on raw tokens.
- **Windows.** A 5-hour window that hit the limit spans reset − 5h to the hit. Accounts are
  switched with `/login` or outside transcripts; only requests after the last `/login` count.
  When the rate-limit log shows multiple accounts active during a window, requests and
  compactions are attributed by `(session, timestamp)` to the hitting `(5h reset, 7d reset)`
  account (flagging if `>5%` of tokens are unattributed); single-account windows keep all
  requests in the time span so unlogged headless (`claude -p`) runs are preserved. A window
  is also flagged if its account started `>10m` before the first logged request, if two
  unattributed windows overlap, or if the rate-limit log shows an unexplained `≥8%` jump
  (`<25K` API tokens per percentage point).
- **Fit (`fit`).** Summary requests for compactions inside each window are added using
  `replay.measure_all` (when enough compactions are measured). Free weights: 1h cache write,
  cache read, output, and factors for Sonnet and Fable (relative to API price ratios). Uncached
  input and 5m writes are tied to 1h writes at API ratios (`0.5` and `0.625`). Loss is
  `log(window total)`. Reports degrees-of-freedom-adjusted RMS, leave-one-out RMS, per-window
  leverage, a date-step confound check at the first Fable window, and an output/input ratio
  profile (while `out=5` is a rescaling of the free fit, not a constrained fit). The bootstrap resamples
  whole 7-day blocks of windows (`8` weeks, since hit windows before the rate-limit log carry no
  account); the Fable factor's interval leaves out the resamples with no Fable-heavy week.
- **Fable guard (`fit`).** A hit window that is `≥10%` Fable is flagged until there are at
  least `3` clean ones (`MIN_FABLE_WINDOWS`), so a free Fable factor does not absorb single-window
  error.
- **Plans (`fit-log`, `fit`).** Plans have different 5-hour budgets. `fit-log` gives every plan
  other than Pro (`pro/default_claude_ai`) a free budget factor relative to Pro, fitted with the
  shared weights, which stay per Pro budget; the bootstrap reports it from the resamples that hold
  both plans. `fit` fits one budget, so it flags hit windows of a non-Pro account.
- **Rate-limit log fit (`fit-log`).** Groups rows by `(5h reset, 7d reset)`, keeps the
  monotonic progression strictly `<100%` (skipping uncollected future lines, stale dips, `100%`
  censoring, and unexplained `≥8%` jumps), and extracts one whole-window observation (`dp ≥ 15%`)
  per window, attributed by `(session, timestamp)` when accounts overlap (preserving single-account
  headless runs). Summary requests are included. With enough variance in 5m writes and Fable
  windows, `fit-log` frees `cw5` (relative to `cw1`) and Fable's own `(write, read, output)`
  weights alongside `read`, `output`, and Sonnet. The bootstrap resamples whole 7d accounts
  (windows of one account share its weekly limit and workload, so they are not independent draws);
  resamples missing a model, or with too few Fable windows for a free Fable fit, are excluded
  instead of filled with `1.0`.
- **Weekly limit (`fit-log`).** On the same `(5h reset, 7d reset)` groups and monotonic `<100%`
  5h progression with `dp ≥ 15%`, the 7d percentage on the first and last row gives the 7d rise.
  The ratio is pooled 5h rise over pooled 7d rise, bootstrapped by 7d account. Attribution and jump
  checks are not applied, since external usage counts toward both limits. The 7d value is logged
  in whole percent, so a single window's ratio is coarse; the pooled one is not. It is computed
  per plan.
- **Replay.** Main-thread sessions and subagent threads since the switch to a 200K window
  (`2026-10-27`) are re-run at other triggers, each thread compacting on its own context. The
  summary request is measured from cost-state minus transcript totals (skipping sessions that also
  compacted a same-model subagent); subagents have no
  cost-state of their own, so theirs is taken to cost what a main thread's does. Growth `g`
  excludes compaction boundaries (allowing non-compaction negative deltas such as
  microcompactions). After a simulated compaction a session restarts at its own post-compaction
  context and cache write (medians of the first request after its real compactions), shrunk toward
  the all-session medians by `k = within / between`-session variance, so a session with one
  compaction is not taken at face value; sessions without one use the medians. The context left is
  not modelled as growing with the trigger: it tracks the triggering turn's overshoot (correlation
  `~0.8`), not the context before that turn (`~-0.1`), and pre-switch compactions at `~268K` left
  less (`40.6K`) than post-switch ones at `~169K` (`47.6K`). Subagent threads get their own
  restart medians and growth, shrunk per thread the same way, or the main-thread ones when fewer
  than `10` subagent compactions (`MIN_COMPACTIONS`) are followed by a request. Main threads write
  to the 1-hour cache; subagent threads write to the 5-minute one and find it cold after 5 minutes.
  `replay` prints one curve over all threads and the best trigger for each kind alone. The
  simulator clamps counterfactual context `cf ≥ min(c, SYSTEM)` and caps/shrinks cache writes to
  `cf` (or `cf - SYSTEM` on cold caches). The analytical optimum, on the main-thread medians, is
  `T* = R + sqrt(2 g (rf R + K0 / r))`. Bootstrap intervals over `replay` resample the fitted
  weights and the parent sessions (each with its subagent threads) together (discrete nearest-rank
  percentiles, so `"never"` is not interpolated). They do not cover the simulator's own error, which `replay` prints as the gap
  between the replay at `168K` and actual usage (`-1.3%` on Opus), nor extrapolation beyond observed
  compaction triggers: nearly all sessions ran at about `168K`, so triggers far from it are
  simulated, not observed.
- **Idle compaction.** About an hour after a session's last request, while the 1-hour cache is
  still warm, Claude Code compacts an open session whose context has reached
  `CLAUDE_CODE_IDLE_COMPACT_MIN_TOKENS` (default `200K`, lowest `100K`), so the next message sends
  a summary instead of rewriting the cold context. `collect` marks a compaction `idle` when the
  transcript's next line is the `Compacted while idle` notice; records collected before that use
  the gap rule (`50–60` minutes after the session's previous request, `IDLE_WINDOW`), which matched
  every notice. The replay undoes real idle compactions like auto ones, then, at the idle threshold
  given by `--idle-threshold` (default `200000`, `0` off), compacts after each idle gap (`≥53`
  minutes, `IDLE_AFTER`) and session end where the session was open, charging a summary request
  that reads the context and restarting the next request at the post-compaction context and write.
  Whether a session was open (and the machine awake) is known where its context reached the
  smallest real idle compaction: open if one fired, closed if not. Below that it is drawn, with a
  fixed seed per session, at the open rates of the known gaps followed by another request and of
  the known session ends, which differ widely (sessions are usually closed when finished). Without
  any real idle compaction every session is assumed open. Subagent threads end with their task
  and never idle-compact. `replay` also sweeps the idle threshold
  over `100K–200K` and off (`IDLE_GRID`) against the triggers, and its bootstrap reports the best
  pair.
- **Credit-table check (by hand).** Claude Code caches a GrowthBook flag, `tengu_amber_tally`,
  in `~/.claude.json`: `fiveHourCredits` per rate-limit tier and `creditsPerMillionTokens` per
  model. Before resuming a session with a cold cache, it warns with
  `context / 1M × creditsPerMillionTokens / fiveHourCredits` as the share of the 5-hour limit
  (seen in Claude Code 2.1.332). So a credit prices a token re-written to cache, which is compared
  with `write / budget` from the fits. It is a client-side estimate for a warning, not the
  server's accounting, and the flag can change or disappear.
- **Other models.** `replay --model` replays a model's own sessions once it has `10` measured
  auto compactions (`MIN_COMPACTIONS`), else Opus's sessions. For models with per-model weights
  fitted directly by `fit-log` (`FITTED_MODEL_W`, currently Fable), `replay` uses those weights
  directly on raw tokens rather than scaling by API price ratios. For models with one fitted
  factor on their API ratios (`FITTED_FACTOR`, currently Sonnet `×1.38`), the fitted scenario
  multiplies the API ratios by it; the API comparison does not. The factor scales every category
  alike, so it changes the totals but not the optimum or the percentages.
- **Limits.** The replay counts limit usage only: it ignores what a compaction does to answer
  quality, how many extra turns a session needs afterwards and latency, which matter most for
  low triggers. The rate-limit log is in whole percent, so a window's end points are off by up
  to half a point (about `1%` of the budget at most, direction unknown, since it is not known
  whether the status line rounds or floors). The window filters (`10` minutes, `8%` jump, `25K`
  tokens per point, `5%` unattributed, `dp ≥ 15`) are judgement calls, and the fits have not been
  re-run with them varied. Fable's weights rest on few windows and `16` compactions, so they are
  the loosest. The idle-compaction open rates rest on a few dozen known gaps, and the idle delay
  is taken as fixed; a session that is closed and later resumed looks like one left open below the
  smallest real idle compaction, which the drawn rates only cover on average.

## Results (2026-12-11)

Measured on one user's **Claude Pro** accounts and, from Dec 3, one **Claude Team Standard** seat
(transcripts from Oct 15, rate-limit log from Nov 12). Budgets are per account and plan; other
plans and other times may differ, and results from them are what would show how plans compare.

### Weights

Fitted on **114 clean whole windows** (`dp ≥ 15%`) in `fit-log` (Nov 12–Dec 11: `105` Pro, `9`
Team Standard; 1 window skipped for an unexplained `+9%` external-usage jump; `0.10%` unattributed
tokens in overlaps; `rms = 1.84` percentage points, median `|error| = 0.58pp`), and compared with
**35 clean hit windows** out of 42 in `fit` (Oct 15–Nov 30, no hits since; in-sample
`rms = 2.95%`, dof-adjusted `3.18%`, leave-one-out `3.70%`). The two fits use the same transcripts
and accounts, so agreement between them is a consistency check, not an independent confirmation:

| weight (relative to input = 1, 1h write = 2) | API | `fit` (35 hit windows, with summaries) | `fit-log` (114 log windows, free Fable) |
|---|---|---|---|
| 5m cache write (`cw5`) | 1.25 | 1.25 (tied) | 2.01 (80%: 1.93–2.20) |
| cache read | 0.05 | 0.0319 (80%: 0.028–0.035) | 0.0373 (80%: 0.0331–0.0396) |
| output | 5 | 7.18 (80%: 5.5–8.9) | 7.96 (80%: 7.42–8.56) |
| Sonnet token vs Opus token | 0.5 | 0.90 (80%: 0.87–1.01) | 0.69 (80%: 0.68–0.71) |
| Fable write / output vs Opus | 2.0 | 3.98 (80%: 3.91–4.06) | 4.41 write / 3.17 output |
| Fable cache read vs Opus read | 1.0 | 1.99 (tied to API ratio) | 2.67 (80%: 1.29–4.21) |

- **5m cache writes (`cw5`)** count about the same as 1h writes (`2.01` vs `2.0`, 80%: `1.93–2.20`),
  rather than `1.25` at API ratios.
- **Opus cache reads** are consistently cheaper relative to writes than on the API (`~0.037` vs
  `0.05` when `write = 2`), while `output` is loosely identified (`~5–9×`). `fit-log`'s Opus
  budget on Pro is `10.41M` input units per 5h (`9.8M` in `fit`).
- **Team Standard.** On the same tokens the Team seat's 5-hour meter moves less: its budget is
  `×1.244` Pro's (80%: `1.239–1.249`; one seat over two weeks, so the interval understates the
  uncertainty). Fitted with one budget for all accounts, its `9` windows were `+24%` off and
  `rms` rose to `4.03pp`; the weights barely move either way (`read 0.0373`, `out 7.85`). The
  `22pp` outlier the 2026-12-06 results put down to a slow 5-hour meter (Fri 12-04 16:20) was its
  first window. Its weekly limit is not larger: `1%` of its 7-day limit is `6.07%` of its 5-hour
  one, so the week holds `6.07 × 1.244 = 7.55` Pro 5-hour budgets, against Pro's `7.65`. The
  largest remaining error, `-10pp`, is the Haiku test window (see "Haiku above 100K"), priced at
  API ratios; without it `rms = 1.59pp`.
- **Date confound resolved.** Adding Nov 16 Fable and Nov 22 Opus hit windows rejects a Nov 12
  budget drop (`rms 12.10%` for `budget ×0.73` with `Fable = 1`, vs `2.95%` with Fable free;
  freeing both gives `Fable ×1.98`, `budget ×0.99`).
- **Sonnet caveat.** In `fit`, Sonnet leans on a few clean windows (`Tue 11-10 20:58`, `Thu 11-26
  01:13` and `Sun 11-29 23:55`, leverage `0.48`, `0.38` and `0.49`); `fit-log` measures Sonnet across
  multiple windows at `×1.38` its API ratio (`0.69` Opus, 80%: `0.68–0.71` Opus).
- **Fable cache reads.** In Fable's own token units (`1h write = 2`), `fit-log` gives Fable
  `read = 0.0226` (80%: `0.0102–0.0379`) and `out = 5.72` (80%: `5.03–6.58`). The ratio of
  Fable's `(read / write)` to Opus's `(read / write)` is `0.60` (Fable's read interval over Opus's
  median read gives roughly `0.27–1.02`), spanning both the API half-read ratio (`0.50`) and flat
  scaling (`1.00`, which also fits at `rms = 2.01pp`, `med = 0.61pp`, `Fable = 3.53× Opus`).
- **Credit table.** Claude Code's own table (see Method) gave Pro `10 000` credits per 5h and
  Opus 5.5 `1 833` credits per million tokens re-cached. So re-caching `1M` Opus tokens costs
  `18.3%` of the 5-hour limit, the same as a budget of `10.9M` input units at `write = 2`. The fits
  give `19.2%` (`fit-log`, `10.41M`) to `20.4%` (`fit`, `9.8M`), within `5–12%`. The table puts
  Sonnet 5.5 at `1 250 / 1 833 = 0.68` of Opus, close to `fit-log`'s `0.69` (80%: `0.68–0.71`).
  It has no Fable entry. The flag is no longer cached here (`CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`
  is set), so the Team tier's credits are unchecked.
- **Weekly limit (Pro).** `1%` of the 7-day limit is `7.65%` of the 5-hour limit (80%: `7.58–7.73`,
  `106` windows; `6.67–8.05` across the `11` weekly accounts), so a full 5-hour window uses `13.1%`
  of the week and the week holds about `7.6` of them. The credit table has no weekly entry.

### Compaction

- **Opus (`168` sessions / `312` compactions):** summary request averages `5.0K` input, `1.0K`
  cache write, `96%` context read, `6.9K` output (median `6.9K`); post-compaction request
  (`n = 403`) has `48.7K` context (`36.3K` written); growth mean `2.25K` (median `1.26K`) per
  request; one compaction costs `133K` input units plus reading the context.
- **Per-session post-compaction context (Opus):** about `28%` of its variance is between sessions.
  Shrunk with `k ≈ 2.6` (a session with two compactions counts a little under half its own
  median), `212` sessions get their own value, `45.0K–53.1K` at `10/90%`; the other `1027`
  replayed sessions use the median. Sessions that keep much more (e.g. one left at `~79K` by large
  web-scraping results) compact as often in the replay as they really did; the overall optimum
  does not move.
- **Fable (`10` sessions / `15` compactions):** summary request averages `5.3K` input, `1.2K`
  cache write, `96%` context read, `10.8K` output; post-compaction request (`n = 15`) has
  `42.9K` context (`30.3K` written); growth mean `3.22K` (median `2.17K`) per request; one
  compaction costs `129K` Fable input units plus reading the context. Its 15 compactions show no
  between-session variance, so every Fable session uses the median.
- **Sonnet (`13` sessions / `22` compactions):** summary request averages `9.3K` input, `4.0K`
  cache write, `97%` context read, `8.7K` output (median `8.2K`); post-compaction request
  (`n = 33`) has `50.4K` context (`38.4K` written); growth mean `3.00K` (median `1.58K`) per
  request; one compaction costs `112K` Opus input units plus reading the context.
- **Subagent threads.** Opus: `19` auto compactions in `47` threads; the first request after one
  (`n = 18`) has `41.5K` context (`35.5K` written), growth mean `3.44K` (median `1.97K`) per
  request; `12` threads get their own shrunk value. Sonnet: `45` auto compactions in `131`
  threads; `n = 45`, `51.6K` context (`45.5K` written), growth mean `5.14K` (median `2.54K`); its
  45 compactions show no between-thread variance, so every thread uses the median. Fable ran no
  subagents. Their summary request is the main-thread one.

### Optimum

Replayed with idle compaction at `130K` (`--idle-threshold 130000`, the setting in use). The plan
does not enter the replay: a larger budget scales every trigger's cost alike.

Main-thread sessions and subagent threads are replayed together, each compacting on its own context.

**Use a trigger of `168K`–`200K` (window `201K`–`233K`) on Opus and Fable, and about `270K` (window
`303K`) on Sonnet.** The replay finds `150K`–`220K` within `1%` of the best on Opus, and its own error
at the trigger in use is `1.3%`, so `190K` (the grid best) and `168K` cannot be told apart. `250K`
and above cost `1.5%` or more; never compacting, `12.5%`. Sonnet's subagent threads move its best from
`200K` to `290K`.

| Model (sessions replayed) | flat range (`≤1%` of best) | grid best (window) | `168K` (`201K` window) | `270K` (`303K` window) |
|---|---|---|---|---|
| **Opus** (`1239` sessions + `47` subagent threads, `424` + `19` comps) | **150K–220K** (`+0.0–0.6%`) | 190K (`223K`, analytic 176K) | +0.3% | +2.0% |
| **Fable** (`52` own sessions, no subagents, `16` comps) | **150K–200K** (`≤1.2%`) | 168K (`201K`, analytic 235K) | +0.0% | +1.8% (API) / +0.9% (fit-log) |
| **Sonnet** (`220` own sessions + `131` subagent threads, `37` + `45` comps) | **200K–never** (`≤0.9%`) | 290K (`323K`, analytic 213K) | +3.6% | +0.0% |

- **Opus:** Resampling the fitted weights (`500` `fit-log` samples) and the parent sessions (each
  with its subagent threads) together, the grid best is `168K / 190K / 190K` at `10/50/90%`;
  `168K` costs `0.1 / 0.3 / 0.5%` over the optimum, `200K` `0.2 / 0.3 / 0.5%` and `270K`
  `1.9 / 2.3 / 2.6%`. This excludes the simulator's `1.3%` error. Main threads alone are best at
  `190K` (`168K` `+0.3%`, `200K` `+0.2%`); subagent threads alone at `168K` (`200K` `+1.3%`,
  `270K` `+2.5%`), but they make `3%` of the requests. Across the 6 full weekly cohorts (`10-27`
  to `12-01`), the best trigger is `150K`, `180K`, `200K`, `170K`, `200K` and `170K`, and `200K` is
  within `1.2%` of each cohort's best (the `12-08` cohort, `129` threads so far, is best at `210K`,
  with `200K` at `+0.3%`). Under API weights the grid best is `150K` (`140K–160K` within `0.3%`;
  `168K` is `+0.7%`, `270K` is `+5.5%`).
- **Fable:** Has `16` auto compactions of its own (`≥10`) and replays its own sessions using
  `fit-log`'s Fable weights (`[1, 2.01, 2, 0.0226, 5.72]`). The best trigger is `160K` / `168K` / `230K`
  at `10/50/90%` of `500` joint weight-and-session draws (`168K` costs `0.0 / 0.1 / 0.7%` over the
  optimum, `200K` `0.1 / 1.0 / 2.2%`, `270K` `0.4 / 1.6 / 3.1%`; its `1.3%` simulator error and
  `16` compactions make it the least certain). (The earlier `250K` recommendation came from replaying
  Opus sessions assuming Fable's half-price API read ratio; on Fable's own higher-growth sessions and
  fitted weights, `250K` costs `+1.5%`.)
- **Sonnet:** Has `22` measured auto compactions (`≥10`) and replays its own threads, at
  `fit-log`'s `×1.38` its API ratio (`0.69` Opus per token). Its `131` subagent threads use `38%`
  of its requests and decide the answer: alone they are best never compacting (`200K` `+3.3%`,
  `270K` `+0.6%`): a compaction restarts them at `51.6K` and rewrites `45.5K` of it, and their
  context grows `5.14K` per request against `3.00K` on main threads. Main threads alone are best
  at `200K` (`270K` `+0.4%`). The best trigger is `220K / 270K / never` at `10/50/90%` of `500`
  draws over its parent sessions (`168K` costs `2.1 / 3.4 / 4.6%`, `200K` `0.4 / 1.0 / 1.5%`,
  `270K` `0.0 / 0.1 / 0.4%`), against a simulator error of `1.7%`. The weekly cohorts disagree
  (best `250K`, `190K`, `130K`, never and `220K`; `168K` in the partial `12-08` one, with `270K`
  at `+0.0%`): the `11-17` one is dominated by two-request sessions that start at `~175K`, which
  the replay compacts at once below that context. Under API weights the grid best is `210K`
  (`270K` `+0.5%`).
- **Haiku:** `<10` measured auto compactions, so it replays the Opus sessions at its API ratios;
  the optimum is `90K` due to its `5×` rate above `100K`, which the subscription limit also
  charges, if less steeply (see "Haiku above 100K"). Main and subagent threads are both best at
  `90K`.

### Idle compaction

- **Observed.** `25` of Opus's `424` auto compactions since the switch were idle ones (Fable: `1` of
  `16`; Sonnet: `5` of `37`), the smallest at `136K`. At or above that context, sessions stayed open
  through `21` of `32` idle gaps that were followed by another request, but only `4` of `217`
  session ends: finished sessions are almost always closed, so idle compaction rarely writes a
  summary nobody reads.
- **Threshold.** The idle threshold barely matters for usage. On Opus, every threshold from `100K` to
  off is within `0.1%` of the best at its own best trigger. The best is `170K` with a `180K` trigger
  (`110K / 150K / 170K` at `10/50/90%` of the bootstrap), and `130K` costs `0.0 / 0.0 / 0.1%` over
  it. Under API weights the best is `100K` with a `150K` trigger. Fable's best is `100K` (`130K` is
  `+0.3%`), on `2` known gaps; Sonnet's is `100K` with a `290K` trigger (`130K` is `+0.2%`).
- **Effect on the trigger.** Modelling idle compaction moves Opus's grid best from `180K` to `190K`
  (main threads alone likewise) and cuts the cost of never compacting from `+15%` to `+12.5%`,
  since sessions that idle are compacted anyway. Without it, the replay charged a cold rewrite after
  each real idle compaction, which had not happened.

### Haiku above 100K

A one-off controlled test (2026-12-02, not a tool output) of whether the subscription limit has the
API's `5×` step for Haiku 5.5 prompts over `100K` tokens. The log fits cannot tell: Haiku is
`0.011%` of the percentage rise over the `86` log windows, only `1` of `131` Haiku requests is
over `100K`, and scaling its contribution from `×0` to `×5` leaves `rms` at `1.77pp`.

- **Design.** Two parent sessions (`claude-haiku-5-5`, medium effort) read synthetic filler files
  up to `81K` (A) and `120K` (B) prompt tokens. Each of `68` headless runs forked a parent
  (`claude -p --resume <id> --fork-session`) and wrote one `~2500`-word essay without tools, so the
  prompt stayed constant and every request was a cache hit (read `80.7K` / `118.9K`, `~0.9K`
  written, `~5.7K` output including thinking). Compaction was off for those processes. A and B ran
  in alternating batches of `10`, four at a time, and the percentages came from the
  `rate_limit_event` each run prints (`1%` resolution). It stopped at the planned budget of `12`
  points of the 5-hour limit (`36%` to `46%`).
- **Result.** `30` A and `38` B requests. At Haiku's under-`100K` API prices an A and a B request
  cost the same (`1 349` vs `1 409` Opus-weighted units, ratio `1.04`), but the meter did not
  treat them alike: the first `10` A requests moved it `0` points, all `30` A about `2` and all
  `38` B about `7`, so `~0.07` vs `~0.18` points per request. Fitting a multiplier on B (offset
  and scale free, quantised readings) gives loss `2.4` at `1×` (no step), `0.11` at `2–3×` and
  `0.5` at `5×` (the API step); losses within `0.5` of the best span `~1.5–5×`, whether the
  status line rounds or floors and however the readings are aligned in time.
- **Reading.** Above `100K` the subscription charges Haiku more per request. `5×` is inside the
  range but the best fit is `2–3×`. On this mix Haiku also counted about `3–7×` its API price ratio
  against Opus (the range follows the multiplier), so it is dearer than API ratios imply.
- **Limits.** One run, `68` requests, two prompt sizes: a sharp step at `100K` and a gradual rise
  with prompt length look alike (prompts of `95K` and `105K` would separate them). The mix is
  output-heavy, so categories are not separated. `replay`'s Haiku figures still use the API's `5×`.
  The test sessions (project `/tmp/haiku-step-test`, 22:15–22:33 CET) sit in the 5-hour window that
  resets at 01:10 CET, where `fit-log` would price them at API ratios.

## Related work

Anthropic does not publish how usage limits weigh tokens or what a plan's budget is. Other
projects measure it too, each on its own account and at a different time, which is one reason
their findings differ:

| Project | Method | Cache read (reported) |
|---|---|---|
| [claude-quota-meter](https://github.com/cwy433-png/claude-quota-meter) | Local proxy, status-line logger and test runs; a shared results format for pooling accounts | about free |
| [claudeusage](https://glama.ai/mcp/servers/syk8015/claudeusage) | Weight fit on 107 five-hour windows from status-line samples | about 1/70 of input |
| [claude-limits-reverse-engineering-skill](https://github.com/buildoak/claude-limits-reverse-engineering-skill) | Formula fit on 11 manual dashboard readings | 0.58 of input |
| [ccmeter](https://github.com/iteebz/ccmeter) | Dollar budget per window over time, to catch changes | API price |
| [claude-meter](https://github.com/abhishekray07/claude-meter) | Proxy capturing rate-limit headers | API price fits best |
| [Medium write-up (Sep 2026)](https://medium.com/@oleksandrslobodianiuk/i-measured-the-claude-max-meter-here-is-what-a-token-actually-weighs-d3385a226d7c) | Controlled `claude -p` runs | about 1/19 of input |

Here a cache read is `0.0373` of an uncached input token (about 1/27), inside that range.

Other tools replay transcripts to pick the auto-compact trigger, pricing tokens at API rates
(Ration also calibrates roughly against the 5-hour meter):

| Project | Method | Recommends |
|---|---|---|
| [context-compaction-threshold](https://github.com/pellorao/context-compaction-threshold) | Replays sessions, fits compaction cost and latency from measured compactions, block bootstrap; also Codex models | `autoCompactWindow` per model, trading cost against compaction time |
| [Ration](https://github.com/KNambiarDJsc/Ration) (`ration governor`) | Replays sessions at candidate windows and picks the best pessimistic case | e.g. `400K` from a 1M default |
| [compactsim](https://github.com/princejain756/compactsim) | Replays `400K` / `250K` / `150K` windows; also ranks tool output by context it occupies | the cheapest of the three |
| [claude-token-experiment](https://github.com/EvanOman/claude-token-experiment) ([write-up](https://evanoman.com/blog/2026/context-cap)) | Replays caps from `200K` to `1M`, then a rule on how cost splits by session length | `200K`, `400K`, `600K` or no cap |
| [Autocompact Threshold Replay](https://autocompact.haoli-agi.com/article/) | A prompt that has the agent replay its own transcripts | depends on the sessions |

The weights move the answer: at API weights this tool's Opus optimum is `150K` rather than
`190K`. What it adds is the replay on weights fitted to the limit itself, from two fits of the same
transcripts that agree with each other (not independent), with account-level bootstrap ranges, with overlapping accounts attributed,
Fable fitted per token type, and each session's own post-compaction context. Pooling results
across accounts and plans is the way to narrow the spread; an export of the fitted weights
without session data is planned.

Whether undisclosed limits meet EU consumer-information rules is argued in Novović,
["A Cat, Bought in a Bag"](https://kluwerlawonline.com/journalarticle/Journal+of+European+Consumer+and+Market+Law/15.4/EuCML2026032)
(*EuCML*, 2026); this project only measures.

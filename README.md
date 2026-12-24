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
uv run --locked cc-compact-tuning replay --model fable   # or sonnet, haiku, opus-5.6, sonnet-5.6
uv run --locked cc-compact-tuning replay --idle-threshold 130000   # your CLAUDE_CODE_IDLE_COMPACT_MIN_TOKENS
uv run --locked cc-compact-tuning fit-log             # weights from the status line's rate-limit log
uv run --locked cc-compact-tuning fit-log --step 2026-12-11   # did the budget change on that date?
uv run --locked cc-compact-tuning fit-log --synthetic # check that fit on a log made from known weights
```

`fit` and `fit-log` save their bootstraps to the data directory, and `replay` prefers
`bootstrap_log.npz` when present (falling back to `bootstrap.npy`). `fit --bootstrap 0` and
`fit-log --synthetic` save nothing. `opus` and `sonnet` mean 5.5.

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

It appends to `CC_TUNING_RATE_LOG`: time, session, model, 5h % and reset, 7d % and reset, plan.

- **When it writes:** only when a session's own numbers change, so an idle session showing
  another account's numbers stays quiet. Only interactive sessions refresh the status line, so
  headless `claude -p` runs are not logged (`fit-log` still counts their tokens when one account
  is active).
- **Pruning:** past 150 000 lines the log is cut to its last 100 000. Run `collect` regularly
  (the timer below does) so it saves the older lines first. Per-session state older than a week
  is deleted; it only holds the session's last line, which is already in the log.
- **Plan:** `subscriptionType/rateLimitTier` from `~/.claude/.credentials.json` (e.g.
  `pro/default_claude_ai`, `team/default_raven`; empty on macOS, where credentials are in the
  Keychain). It is the latest login's, which sessions started before a switch don't use, so a 7d
  account gets the plan most of its lines carry. Lines logged before this column have none: map
  their 7d accounts in `plans.json` in the data directory (`{"<7d reset>": "<plan>"}`, which also
  overrides the logged plan); accounts with neither count as Pro.

## Development

```sh
mise install && mise run check   # ruff lint and format check, pytest, actionlint, gitleaks
mise run format                  # ruff format
mise tasks ls                    # every task
```

Without mise, the lint and test checks with uv (`mise run check` also runs actionlint and
gitleaks):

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
limit hits, logins, cost-state records and the rate-limit log. It comes to about 4.4 MB
for 98K requests. Tool output and message text are not kept.

A systemd user timer runs `mise run collect` daily:

```sh
ln -sf ~/src/cc-compact-tuning/systemd/cc-compact-tuning-collect.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now cc-compact-tuning-collect.timer
```

`WorkingDirectory` in the service assumes the clone is at `~/src/cc-compact-tuning`; edit it if
yours is elsewhere.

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
  whole 7-day blocks of windows (`10` weeks, since hit windows before the rate-limit log carry no
  account); the Fable factor's interval leaves out the resamples with no Fable-heavy week.
- **Fable guard (`fit`).** A hit window that is `≥10%` Fable is flagged until there are at
  least `3` clean ones (`MIN_FABLE_WINDOWS`), so a free Fable factor does not absorb single-window
  error.
- **5.6 models.** Opus 5.6 and Sonnet 5.6 are separate models from 5.5. Both fits give each its own
  factor relative to its 5.5 version once `3` windows are `≥10%` that model (at API prices); until
  then both leave such windows out and count smaller amounts as 5.5. `replay` borrows the 5.5
  version's fitted weights, and says so, until `FITTED_FACTOR` or `FITTED_MODEL_W` has the model.
  Every command warns about requests on models that `pricing.py` does not list, which count at Opus
  5.5 prices.
- **Promotions.** Anthropic sometimes counts plan usage at a fraction of its normal rate. `windows`,
  `fit` and `fit-log` scale the tokens of requests and compaction summaries inside such a period
  (`pricing.PROMOTIONS`) by that fraction, on every model, so the fitted weights and budgets are at the
  normal rate. The one listed is the
  [Holiday 2026 usage promotion](https://support.claude.com/en/articles/19096155-holiday-2026-usage-promotion):
  half rate from Dec 21 20:00 to Jan 4 01:00 CET. It assumes the account is eligible. `replay` ignores
  promotions, which scale every trigger's cost alike.
- **Plans (`fit-log`, `fit`).** Plans have different 5-hour budgets. `fit-log` gives every plan
  other than Pro (`pro/default_claude_ai`) a free budget factor relative to Pro, fitted with the
  shared weights, which stay per Pro budget; the bootstrap reports it from the resamples that hold
  both plans. `fit` fits one budget, so it flags hit windows of a non-Pro account.
- **Rate-limit log fit (`fit-log`).** Groups rows by `(5h reset, 7d reset)`, keeps the monotonic
  progression strictly `<100%` (skipping uncollected future lines, stale dips, `100%` censoring, and
  unexplained `≥8%` jumps), and extracts one whole-window observation (`dp ≥ 15%`) per window,
  attributed as in Windows. Summary requests are included. With enough variance in 5m writes and
  Fable windows, `fit-log` frees `cw5` (relative to `cw1`) and Fable's own `(write, read, output)`
  weights alongside `read`, `output`, and Sonnet. The bootstrap resamples whole 7d accounts (windows
  of one account share its weekly limit and workload, so they are not independent draws); resamples
  missing a model, or with too few Fable windows for a free Fable fit, are excluded instead of
  filled with `1.0`.
- **Weekly limit (`fit-log`).** On the same windows, without attribution and jump checks since
  external usage counts toward both limits, the 7d percentage on the first and last row gives the 7d
  rise. The ratio is pooled 5h rise over pooled 7d rise, bootstrapped by 7d account. The 7d value is
  logged in whole percent, so a single window's ratio is coarse; the pooled one is not. It is
  computed per plan.
- **Budget change (`fit-log --step DATE`).** Refits with one more free factor shared by all plans:
  the budget of windows starting on or after `DATE` (local midnight) relative to those before,
  bootstrapped by 7d account. It also prints the weekly ratio before and from `DATE`. A factor
  below `1` means a smaller 5-hour budget.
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
  between the replay at `168K` and actual usage (`-1.0%` on Opus), nor extrapolation beyond observed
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
- **Other models.** `replay --model` replays a model's own sessions once it has `10` measured auto
  compactions (`MIN_COMPACTIONS`), else Opus's sessions (for a 5.6 model, its 5.5 version's first). For models with per-model weights fitted
  directly by `fit-log` (`FITTED_MODEL_W`, currently Fable), `replay` uses them on raw tokens
  instead of API price ratios. For models with one fitted factor on their API ratios
  (`FITTED_FACTOR`, currently Sonnet `×1.38`), the fitted scenario multiplies the API ratios by it;
  the API comparison does not. The factor scales every category alike, so it changes the totals but
  not the optimum or the percentages.
- **Limits.** The replay counts limit usage only: it ignores what a compaction does to answer
  quality, how many extra turns a session needs afterwards and latency, which matter most for low
  triggers. The rate-limit log is in whole percent, so a window's end points are off by up to half a
  point (about `1%` of the budget at most, direction unknown, since it is not known whether the
  status line rounds or floors). The window filters' thresholds are judgement calls, and the fits
  have not been re-run with them varied. Fable's weights rest on few windows and `16` compactions,
  so they are the loosest. The idle-compaction open rates rest on a few dozen known gaps, and the
  idle delay is taken as fixed; a session that is closed and later resumed looks like one left open
  below the smallest real idle compaction, which the drawn rates only cover on average.

## Results (2026-12-21)

Measured on one user's **Claude Pro** accounts and, from Dec 3, one **Claude Team Standard** seat
(transcripts from Oct 15, rate-limit log from Nov 12). Budgets are per account and plan; other
plans and other times may differ.

### Weights

Fitted on **144 clean whole windows** (`dp ≥ 15%`) in `fit-log` (Nov 12–Dec 21: `122` Pro, `22`
Team Standard; 2 windows skipped for unexplained `+9%` / `+23%` external-usage jumps and 1 left out
for its Opus 5.6 share, see below; `0.09%`
unattributed tokens in overlaps; `rms = 4.22` percentage points, median `|error| = 0.52pp`;
excluding one Dec 18 Team window with external usage in small steps, `rms = 1.76pp`, median
`|error| = 0.52pp`), and compared with **39 clean hit windows** out of 48 in `fit` (Oct 15–Dec 21;
in-sample `rms = 3.03%`, dof-adjusted `3.25%`, leave-one-out `3.66%`). The two fits use the same
transcripts and accounts, so agreement between them is a consistency check, not an independent
confirmation:

| weight (relative to input = 1, 1h write = 2) | API | `fit` (39 hit windows, with summaries) | `fit-log` (144 log windows, free Fable) |
|---|---|---|---|
| 5m cache write (`cw5`) | 1.25 | 1.25 (tied) | 2.00 (80%: 1.95–2.10) |
| cache read | 0.05 | 0.0283 (80%: 0.020–0.033) | 0.0371 (80%: 0.0335–0.0390) |
| output | 5 | 8.20 (80%: 6.1–9.7) | 8.01 (80%: 7.61–8.52) |
| Sonnet token vs Opus token | 0.5 | 0.88 (80%: 0.85–0.98) | 0.69 (80%: 0.68–0.70) |
| Fable write / output vs Opus | 2.0 | 3.86 (80%: 3.75–4.02) | 4.42 write / 3.15 output |
| Fable cache read vs Opus read | 1.0 | 1.93 (tied to API ratio) | 2.68 (80%: 1.40–4.12) |

- **5m cache writes (`cw5`)** count about the same as 1h writes, not `1.25` as at API ratios.
- **Opus cache reads** are consistently cheaper relative to writes than on the API, while `output`
  is loosely identified (`~6–10×`). `fit-log`'s Opus budget on Pro is `10.42M` input units per 5h
  (`10.0M` in `fit`).
- **No quota cut (Dec 11–21).** `fit-log --step 2026-12-15` puts the 5-hour budget of the `19`
  windows from then at `×1.002` the `125` before (80%: `0.997–1.007`); `--step 2026-12-11` (`30`
  vs `114`) gives `×1.001` (`0.997–1.004`), and scanning every day Dec 11–20 stays within
  `1.000–1.003`. The four clean Pro hit windows since Nov 30 (Dec 14, 15, 20 and 21) ran out at
  `99.1%`, `93.5%`, `100.6%` and `100.3%` of `fit`'s budget, inside its error, and `18` of the `19` log
  windows from Dec 15–21 (all but the Dec 18 one below) match predicted usage within `-1.37pp` to
  `+1.01pp`. One `1%` of Pro's
  7-day limit is `7.62%` of its 5-hour one from Dec 15 (`2` weekly accounts) against `7.64%`
  before, inside the per-account spread (`6.67–8.05`).
- **Opus 5.6 counts like 5.5 (2026-12-24).** With the holiday promotion modelled (see Method),
  `fit-log` puts 5.6 at `×1.01` its 5.5 version (`1.00 / 1.01 / 1.01` at `10/50/90%`) and `fit` at
  `×1.00`. All 5.6 use so far (from Dec 21 20:45) falls inside the promotion, so this rests on
  Anthropic's stated half rate; without it the factor is `×0.50`. Windows after Jan 4 will test it.
- **Team Standard.** On the same tokens the Team seat's 5-hour meter moves less: its budget is
  `×1.243` Pro's (80%: `1.234–1.247`; one seat over three weeks, so the interval understates the
  uncertainty). One Team window (`Fri 12-18 14:10`, `obs = 95%`, `pred = 49.0%`, `-46.0pp`)
  drives overall `rms` from `1.76pp` to `4.22pp`: it matched local tokens through `16:50`, then
  rose `+70pp` vs `25%` local in `1–4pp` steps (under the `≥8%` single-step jump filter), with
  surrounding `7d` gaps and a flagged `+23%` jump the next night confirming external usage on that
  seat. Clean Team windows immediately afterward (Sat/Mon) match within `±1.4pp`. Its weekly limit
  is not larger: `1%` of its 7-day limit is `6.00%` of its 5-hour one (`6.10%` on earlier clean
  weeks, `5.82%` in the Dec 15–21 week with external usage), so the week holds about `7.5–7.6` Pro
  5-hour budgets against Pro's `7.64`. The largest remaining residual, `-9.9pp`, is the Haiku test
  window (see "Haiku above 100K"), priced at API ratios.
- **Date confound resolved.** Adding Nov 16 Fable and Nov 22 Opus hit windows rejects a Nov 12
  budget drop (`rms 14.23%` for `budget ×0.77` with `Fable = 1`, vs `3.03%` with Fable free;
  freeing both gives `Fable ×1.91`, `budget ×0.98`, `rms 2.98%`).
- **Sonnet caveat.** In `fit`, Sonnet leans on a few clean windows (`Tue 11-10 20:58`, `Thu 11-26
  01:13` and `Sun 11-29 23:55`, leverage `0.47`, `0.37` and `0.49`); `fit-log` measures Sonnet across
  multiple windows at `×1.38` its API ratio.
- **Fable cache reads.** In Fable's own token units (`1h write = 2`), `fit-log` gives Fable
  `read = 0.0225` (80%: `0.0113–0.0361`) and `out = 5.71` (80%: `5.03–6.59`). The ratio of
  Fable's `(read / write)` to Opus's `(read / write)` is `0.61` (Fable's read interval over Opus's
  median read gives roughly `0.30–0.97`), spanning the API half-read ratio (`0.50`) and nearly flat
  scaling (`1.00`, which also fits at `rms = 4.29pp`, `med = 0.51pp`, `Fable = 3.52× Opus`).
- **Credit table.** Claude Code's own table (see Method) gave Pro `10 000` credits per 5h and
  Opus 5.5 `1 833` credits per million tokens re-cached. So re-caching `1M` Opus tokens costs
  `18.3%` of the 5-hour limit, the same as a budget of `10.9M` input units at `write = 2`. The fits
  give `19.2%` (`fit-log`, `10.42M`) to `20.0%` (`fit`, `10.0M`), within `5–9%`. The table puts
  Sonnet 5.5 at `1 250 / 1 833 = 0.68` of Opus, close to `fit-log`'s `0.69`.
  It has no Fable entry. The flag is no longer cached here (`CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`
  is set), so the Team tier's credits are unchecked.
- **Weekly limit (Pro).** `1%` of the 7-day limit is `7.64%` of the 5-hour limit (80%: `7.58–7.71`,
  `124` windows; `6.67–8.05` across the `14` weekly accounts), so a full 5-hour window uses `13.1%`
  of the week and the week holds about `7.6` of them. The credit table has no weekly entry.

### Compaction

- **Opus (`196` sessions / `354` compactions):** summary request averages `4.9K` input, `1.0K`
  cache write, `96%` context read, `6.9K` output (median `6.8K`); post-compaction request
  (`n = 475`) has `47.3K` context (`34.7K` written); growth mean `2.21K` (median `1.23K`) per
  request; one compaction costs `130K` input units plus reading the context.
- **Per-session post-compaction context (Opus):** about `34%` of its variance is between sessions.
  Shrunk with `k ≈ 1.9` (a session with two compactions counts just over half its own
  median), `258` sessions get their own value, `42.8K–52.8K` at `10/90%`; the other `1296`
  replayed sessions use the median. Sessions that keep much more (e.g. one left at `~79K` by large
  web-scraping results) compact as often in the replay as they really did; the overall optimum
  does not move.
- **Fable (`10` sessions / `15` compactions):** summary request averages `5.3K` input, `1.2K`
  cache write, `96%` context read, `10.8K` output; post-compaction request (`n = 15`) has
  `42.9K` context (`30.3K` written); growth mean `3.22K` (median `2.17K`) per request; one
  compaction costs `129K` Fable input units plus reading the context. Its 15 compactions show no
  between-session variance, so every Fable session uses the median. No Fable sessions since Dec 11.
- **Sonnet (`14` sessions / `23` compactions):** summary request averages `8.9K` input, `3.8K`
  cache write, `97%` context read, `8.6K` output (median `7.8K`); post-compaction request
  (`n = 33`) has `50.4K` context (`38.4K` written); growth mean `3.01K` (median `1.57K`) per
  request; one compaction costs `111K` Opus input units plus reading the context.
- **Subagent threads.** Opus: `22` auto compactions in `76` threads; the first request after one
  (`n = 21`) has `40.8K` context (`34.8K` written), growth mean `3.25K` (median `1.90K`) per
  request; `15` threads get their own shrunk value. Sonnet: `46` auto compactions in `157`
  threads; `n = 46`, `50.1K` context (`44.0K` written), growth mean `5.15K` (median `2.58K`); its
  46 compactions show no between-thread variance, so every thread uses the median. Fable ran no
  subagents. Their summary request is the main-thread one.

### Optimum

Replayed with idle compaction at `130K` (`--idle-threshold 130000`, the setting in use). The plan
does not enter the replay: a larger budget scales every trigger's cost alike.

**Use a trigger of `168K`–`200K` (window `201K`–`233K`) on Opus 5.5 and Fable, about `250K` (window
`283K`, provisional) on Opus 5.6, and about `270K` (window `303K`) on Sonnet.** On Opus 5.5 the replay's own error at the trigger in use is `1.0%`, so `180K`
(the grid best), `168K` and `190K` cannot be told apart. `250K` and above cost `1.5%` or more; never
compacting, `12.2%`.

| Model (sessions replayed) | flat range (`≤1%` of best) | grid best (window) | `168K` (`201K` window) | `270K` (`303K` window) |
|---|---|---|---|---|
| **Opus** (`1554` sessions + `76` subagent threads, `502` + `22` comps) | **140K–220K** (`+0.0–1.0%`) | 180K (`213K`, analytic 172K) | +0.3% | +2.0% |
| **Fable** (`52` own sessions, no subagents, `16` comps) | **150K–200K** (`≤1.2%`) | 168K (`201K`, analytic 236K) | +0.0% | +1.8% (API) / +0.9% (fit-log) |
| **Sonnet** (`237` own sessions + `157` subagent threads, `37` + `46` comps) | **200K–never** (`≤0.9%`) | 290K (`323K`, analytic 213K) | +3.5% | +0.0% |

- **Opus:** Resampling the fitted weights (`500` `fit-log` samples) and the parent sessions (each
  with its subagent threads) together, the grid best is `180K / 190K / 200K` at `10/50/90%`; `168K`
  costs `0.2 / 0.4 / 0.6%` over the optimum, `200K` `0.0 / 0.1 / 0.3%` and `270K` `1.6 / 2.0 /
  2.4%`. Main threads alone are best at `180K` (`168K` `+0.4%`, `200K` `+0.1%`); subagent threads
  alone at `200K` (`168K` `+0.2%`, `270K` `+0.9%`), making `4%` of the requests. Across the 8
  weekly cohorts (`10-27` to `12-15`), the best trigger is `150K`, `180K`, `200K`, `200K`, `200K`,
  `170K`, `200K` and `200K`, and `200K` is within `1.1%` of each cohort's best. Under API weights
  the grid best is `150K` (`140K–160K` within `0.2%`; `168K` is `+0.7%`, `270K` is `+5.6%`).
- **Opus 5.6 (2026-12-24, provisional):** Three days of its own sessions (`176` + `13` subagent
  threads, `113` + `12` compactions), on 5.5's fitted weights. The grid best is `250K` (window
  `283K`), `220K / 250K / 280K` at `10/50/90%` of the bootstrap; `180K` costs `+0.7%`, `168K` `+2.2%`,
  `200K` `+0.8%`, `270K` `+0.3%`, never `+10.3%`. Under API weights the best is `180K` and `250K` costs
  `+1.1%`. The simulator's error is `2.3%`, more than these gaps, so the case for `250K` is mostly fewer
  compactions: `55` on main threads against `105` at `180K`. 5.6 compacts once per `42` requests (5.5
  since Dec 1: `176`), because its context grows `5.68K` per request (median `2.59K`) against 5.5's
  `2.21K` (`1.23K`): it makes more tool calls per request (`1.59` vs `0.95`) with larger Bash results
  (`6.4K` vs `2.5K` characters). The promotion halves every category alike, so it does not move the
  optimum.
- **Fable:** Has `16` auto compactions of its own (`≥10`) and replays its own sessions using
  `fit-log`'s Fable weights (`[1, 2.00, 2, 0.0225, 5.71]`). The best trigger is `160K` / `170K` / `300K`
  at `10/50/90%` of `498` joint weight-and-session draws (`168K` costs `0.0 / 0.3 / 2.4%` over the
  optimum, `200K` `0.3 / 1.5 / 3.0%`, `270K` `0.3 / 1.1 / 3.9%`; its `1.3%` simulator error and
  `16` compactions make it the least certain). (The earlier `250K` recommendation came from replaying
  Opus sessions assuming Fable's half-price API read ratio; on Fable's own higher-growth sessions and
  fitted weights, `250K` costs `+1.5%`.)
- **Sonnet:** Has `23` measured auto compactions (`≥10`) and replays its own threads, at `fit-log`'s
  `×1.38` its API ratio. Its `157` subagent threads use `41%` of its requests and decide the answer:
  alone they are best never compacting (`200K` `+2.8%`, `270K` `+0.4%`): a compaction restarts them
  at `50.1K` and rewrites `44.0K` of it, and their context grows `5.15K` per request against `3.01K`
  on main threads. Main threads alone are best at `200K` (`270K` `+0.4%`). The best trigger is `250K
  / 280K / never` at `10/50/90%` of `500` draws over its parent sessions (`168K` costs `2.5 / 3.7 /
  4.7%`, `200K` `0.5 / 1.0 / 1.6%`, `270K` `0.0 / 0.1 / 0.4%`), against a simulator error of `1.3%`.
  The weekly cohorts disagree (best `250K`, `190K`, `130K`, never, `220K`, `250K` and `270K`): the
  `11-17` one is dominated by two-request sessions that start at `~175K`, which the replay compacts
  at once below that context. Under API weights the grid best is `210K` (`270K` `+0.4%`).
- **Haiku:** `<10` measured auto compactions, so it replays the Opus sessions at its API ratios;
  the optimum is `90K` due to its `5×` rate above `100K`, which the subscription limit also
  charges, if less steeply (see "Haiku above 100K"). Main and subagent threads are both best at
  `90K`.

### Idle compaction

- **Observed.** `35` of Opus's `502` auto compactions since the switch were idle ones (Fable: `1` of
  `16`; Sonnet: `5` of `37`), the smallest at `131K`. At or above that context, sessions stayed open
  through `29` of `45` idle gaps that were followed by another request, but only `6` of `292`
  session ends: finished sessions are almost always closed, so idle compaction rarely writes a
  summary nobody reads.
- **Threshold.** The idle threshold barely matters for usage. On Opus, every threshold from `100K` to
  off is within `0.1%` of the best at its own best trigger. The best is `140K` with a `180K` trigger
  (`130K / 140K / 170K` at `10/50/90%` of the bootstrap), and `130K` costs `0.0 / 0.0 / 0.1%` over
  it. Under API weights the best is `100K` with a `150K` trigger. Fable's best is `100K` (`130K` is
  `+0.3%`), on `2` known gaps; Sonnet's is `100K` with a `290K` trigger (`130K` is `+0.2%`).
- **Effect on the trigger.** Modelling idle compaction leaves Opus's grid best at `180K` (`190K`
  costs `+0.0%` with it, `+0.2%` without) and cuts the cost of never compacting from `+15.2%` to
  `+12.2%`, since sessions that idle are compacted anyway. Without it, the replay charged a cold
  rewrite after each real idle compaction, which had not happened.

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

Here a cache read is `0.0371` of an uncached input token (about 1/27), inside that range.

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
`180K`. What it adds is the replay on weights fitted to the limit itself, from two fits of the same
transcripts, with account-level bootstrap ranges, with overlapping accounts attributed,
Fable fitted per token type, and each session's own post-compaction context. Pooling results
across accounts and plans is the way to narrow the spread; an export of the fitted weights
without session data is planned.

Whether undisclosed limits meet EU consumer-information rules is argued in Novović,
["A Cat, Bought in a Bag"](https://kluwerlawonline.com/journalarticle/Journal+of+European+Consumer+and+Market+Law/15.4/EuCML2026032)
(*EuCML*, 2026); this project only measures.

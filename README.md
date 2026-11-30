# cc-compact-tuning

Fits how a Claude subscription's usage limits weigh each kind of token, using Claude Code
transcripts, then replays real sessions to find the auto-compact window that uses the least
of the limit.

> **Unofficial, and fragile by nature.** This reads Claude Code's local transcript files and
> the status line's rate-limit fields, neither of which Anthropic documents or promises to keep
> stable. How the usage limits weigh tokens is not published either: the weights here are
> estimates fitted to one user's Claude Pro accounts, and Anthropic can change them without notice (they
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
time, session, model, 5h % and reset, 7d % and reset.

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
limit hits, logins, cost-state records and the rate-limit log. It comes to about 2.3 MB
for 58K requests. Tool output and message text are not kept.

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
  profile (while `out=5` is a rescaling of the free fit, not a constrained fit).
- **Fable guard (`fit`).** A hit window that is `≥10%` Fable is flagged until there are at
  least `3` clean ones (`MIN_FABLE_WINDOWS`), so a free Fable factor does not absorb single-window
  error.
- **Rate-limit log fit (`fit-log`).** Groups rows by `(5h reset, 7d reset)`, keeps the
  monotonic progression strictly `<100%` (skipping uncollected future lines, stale dips, `100%`
  censoring, and unexplained `≥8%` jumps), and extracts one whole-window observation (`dp ≥ 15%`)
  per window, attributed by `(session, timestamp)` when accounts overlap (preserving single-account
  headless runs). Summary requests are included. With enough variance in 5m writes and Fable
  windows, `fit-log` frees `cw5` (relative to `cw1`) and Fable's own `(write, read, output)`
  weights alongside `read`, `output`, and Sonnet; bootstrap resamples over windows exclude
  resamples missing a model instead of filling `1.0`.
- **Weekly limit (`fit-log`).** On the same `(5h reset, 7d reset)` groups and monotonic `<100%`
  5h progression with `dp ≥ 15%`, the 7d percentage on the first and last row gives the 7d rise.
  The ratio is pooled 5h rise over pooled 7d rise, bootstrapped by window. Attribution and jump
  checks are not applied, since external usage counts toward both limits. The 7d value is logged
  in whole percent, so a single window's ratio is coarse; the pooled one is not.
- **Replay.** Main-thread sessions since the switch to a 200K window (`2026-10-27`) are re-run
  at other triggers. The summary request is measured from cost-state minus transcript totals;
  growth `g` excludes compaction boundaries (allowing non-compaction negative deltas such as
  microcompactions). After a simulated compaction a session restarts at its own post-compaction
  context and cache write (medians of the first request after its real compactions), shrunk toward
  the all-session medians by `k = within / between`-session variance, so a session with one
  compaction is not taken at face value; sessions without one use the medians. The context left is
  not modelled as growing with the trigger: it tracks the triggering turn's overshoot (correlation
  `~0.8`), not the context before that turn (`~-0.1`), and pre-switch compactions at `~268K` left
  less (`40.6K`) than post-switch ones at `~169K` (`47.6K`). The simulator clamps counterfactual
  context `cf ≥ min(c, SYSTEM)` and caps/shrinks cache writes to `cf` (or `cf - SYSTEM` on cold
  caches). The analytical optimum, on the all-session medians, is
  `T* = R + sqrt(2 g (rf R + K0 / r))`. Bootstrap intervals over `replay` reflect weight
  uncertainty only (using discrete nearest-rank percentiles so `"never"` is not interpolated),
  not session sampling or extrapolation beyond observed compaction triggers.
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
  factor on their API ratios (`FITTED_FACTOR`, currently Sonnet `×1.47`), the fitted scenario
  multiplies the API ratios by it; the API comparison does not. The factor scales every category
  alike, so it changes the totals but not the optimum or the percentages.

## Results (2026-11-30)

Measured on one user's **Claude Pro** accounts (transcripts from Oct 15, rate-limit log from
Nov 12). Budgets are per account and plan; other plans and other times may differ, and results
from them are what would show how plans compare.

### Weights

Fitted on **80 clean whole windows** (`dp ≥ 15%`) in `fit-log` (Nov 12–30; 1 window skipped for an
unexplained `+9%` external-usage jump; `0.04%` unattributed tokens in overlaps; `rms = 1.83`
percentage points, median `|error| = 0.70pp`), and cross-checked on **34 clean hit windows** out
of 41 in `fit` (Oct 15–Nov 29; in-sample `rms = 2.93%`, dof-adjusted `3.17%`, leave-one-out
`3.73%`):

| weight (relative to input = 1, 1h write = 2) | API | `fit` (34 hit windows, with summaries) | `fit-log` (80 log windows, free Fable) |
|---|---|---|---|
| 5m cache write (`cw5`) | 1.25 | 1.25 (tied) | 2.16 (80%: 1.98–3.00) |
| cache read | 0.05 | 0.0327 (80%: 0.025–0.043) | 0.0368 (80%: 0.0344–0.0386) |
| output | 5 | 6.81 (80%: 4.5–9.3) | 8.04 (80%: 7.12–8.61) |
| Sonnet token vs Opus token | 0.5 | 0.94 (80%: 0.88–1.02) | 0.68 (80%: 0.56–0.76) |
| Fable write / output vs Opus | 2.0 | 4.02 (80%: 3.81–4.31) | 4.34 write / 3.15 output |
| Fable cache read vs Opus read | 1.0 | 2.01 (tied to API ratio) | 2.81 (80%: 1.51–3.97) |

- **5m cache writes (`cw5`)** count about the same as 1h writes (`2.16` vs `2.0`, 80%: `1.98–3.00`),
  rather than `1.25` at API ratios.
- **Opus cache reads** are consistently cheaper relative to writes than on the API (`~0.037` vs
  `0.05` when `write = 2`), while `output` is loosely identified (`~5–9×`). `fit-log`'s Opus
  budget on Pro is `10.42M` input units per 5h (`9.6M` in `fit`).
- **Date confound resolved.** Adding Nov 16 Fable and Nov 22 Opus hit windows rejects a Nov 12
  budget drop (`rms 11.82%` for `budget ×0.72` with `Fable = 1`, vs `2.93%` with Fable free;
  freeing both gives `Fable ×1.98`, `budget ×0.98`).
- **Sonnet caveat.** In `fit`, Sonnet leans on a few clean windows (`Tue 11-10 20:58`, `Thu 11-26
  01:13` and `Sun 11-29 23:55`, leverage `0.50`, `0.39` and `0.52`); `fit-log` measures Sonnet across
  multiple windows at `×1.36` its API ratio (`0.68` Opus, 80%: `0.56–0.76` Opus).
- **Fable cache reads.** In Fable's own token units (`1h write = 2`), `fit-log` gives Fable
  `read = 0.0238` (80%: `0.0126–0.0397`) and `out = 5.84` (80%: `5.11–7.67`). The ratio of
  Fable's `(read / write)` to Opus's `(read / write)` is `0.65` (Fable's read interval over Opus's
  median read gives roughly `0.34–1.08`), spanning both the API half-read ratio (`0.50`) and flat
  scaling (`1.00`, which also fits at `rms = 2.03pp`, `med = 0.70pp`, `Fable = 3.53× Opus`).
- **Credit table.** Claude Code's own table (see Method) gives Pro `10 000` credits per 5h and
  Opus 5.5 `1 833` credits per million tokens re-cached. So re-caching `1M` Opus tokens costs
  `18.3%` of the 5-hour limit, the same as a budget of `10.9M` input units at `write = 2`. The fits
  give `19.2%` (`fit-log`, `10.42M`) to `20.8%` (`fit`, `9.6M`), within `5–14%`. The table puts
  Sonnet 5.5 at `1 250 / 1 833 = 0.68` of Opus, the same as `fit-log`'s `0.68` (80%: `0.56–0.76`).
  It has no Fable entry.
- **Weekly limit.** `1%` of the 7-day limit is `7.66%` of the 5-hour limit (80%: `7.60–7.72`,
  `81` windows; `6.67–8.05` across the `9` weekly accounts), so a full 5-hour window uses `13.1%`
  of the week and the week holds about `7.6` of them. The credit table has no weekly entry.

### Compaction

- **Opus (`137` sessions / `268` compactions):** summary request averages `4.9K` input, `1.0K`
  cache write, `96%` context read, `6.8K` output (median `6.8K`); post-compaction request
  (`n = 349`) has `48.7K` context (`36.1K` written); growth mean `2.24K` (median `1.28K`) per
  request; one compaction costs `133K` input units plus reading the context.
- **Per-session post-compaction context (Opus):** `34%` of its variance is between sessions.
  Shrunk with `k ≈ 1.9` (a session with two compactions counts about half its own median), `173`
  sessions get their own value, `44.0K–54.8K` at `10/90%`; the other `762` replayed sessions use the median.
  Sessions that keep much more (e.g. one left at `~79K` by large web-scraping results) now compact
  as often in the replay as they really did; the overall optimum does not move.
- **Fable (`10` sessions / `15` compactions):** summary request averages `5.3K` input, `1.2K`
  cache write, `96%` context read, `10.8K` output; post-compaction request (`n = 15`) has
  `42.9K` context (`30.3K` written); growth mean `3.22K` (median `2.17K`) per request; one
  compaction costs `130K` Fable input units plus reading the context. Its 15 compactions show no
  between-session variance, so every Fable session uses the median.

### Optimum

| Model (sessions replayed) | flat range (`≤1%` of best) | grid best (window) | `168K` (`201K` window) | `270K` (`303K` window) |
|---|---|---|---|---|
| **Opus** (`935` sessions, `367` comps) | **150K–220K** (`+0.0–0.7%`) | 180K (`213K`, analytic 177K) | +0.3% | +2.4% |
| **Fable** (`52` own sessions, `16` comps) | **160K–200K** (`≤1.2%`) | 168K (`201K`, analytic 231K) | +0.0% | +2.9% (API) / +2.0% (fit-log) |

- **Opus:** Under `500` `fit-log` bootstrap weight samples (weight uncertainty only), the grid best
  is `180K / 180K / 180K` at `10/50/90%` (`168K` penalty `0.2 / 0.3 / 0.3%`, `270K` penalty
  `2.1 / 2.5 / 2.9%`). Across the 5 weekly cohorts (`10-27` to `11-24`), the best trigger is
  `150K`, `180K`, `180K`, `170K` and `220K`, and `200K` is within `1.0%` of each cohort's best.
  Under API weights the grid best is `150K` (`140K–160K` within `0.2%`; `168K` is `+0.6%`, `270K`
  is `+6.2%`).
- **Fable:** Now has `16` auto compactions of its own (`≥10`) and replays its own sessions using
  `fit-log`'s Fable weights (`[1, 2.16, 2, 0.0238, 5.84]`). The best trigger is `168K` at the
  `10/50%` bootstrap weight samples and `300K` at `90%` (`168K` penalty `0.0 / 0.0 / 0.8%`, `270K`
  penalty `0.8 / 2.2 / 3.9%`). (The earlier `250K` recommendation came from replaying Opus sessions
  assuming Fable's half-price API read ratio; on Fable's own higher-growth sessions and fitted
  weights, `250K` costs `+1.6%`.)
- **Sonnet & Haiku:** `<10` measured auto compactions, so both replay the Opus sessions, Sonnet
  at `fit-log`'s `×1.36` its API ratio (`0.68` Opus per token; one compaction `90K` units) and
  Haiku at its API ratios (`Sonnet` optimum `150K–220K`, `Haiku` `90K` due to its `5×` rate above
  `100K`).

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

Here a cache read is `0.0368` of an uncached input token (about 1/27), inside that range.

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
`180K`. What it adds is the replay on weights fitted to the limit itself, from two independent
fits that cross-check each other with bootstrap ranges, with overlapping accounts attributed,
Fable fitted per token type, and each session's own post-compaction context. Pooling results
across accounts and plans is the way to narrow the spread; an export of the fitted weights
without session data is planned.

Whether undisclosed limits meet EU consumer-information rules is argued in Novović,
["A Cat, Bought in a Bag"](https://kluwerlawonline.com/journalarticle/Journal+of+European+Consumer+and+Market+Law/15.4/EuCML2026032)
(*EuCML*, 2026); this project only measures.

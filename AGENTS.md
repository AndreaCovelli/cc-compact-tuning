# AGENTS.md

Read `README.md` first. Run `mise run check` before committing.

## Code

- Modules take paths and the store as arguments; only `cli.py` builds `Settings`. Keep it so
  tests can use `tmp_path` and `monkeypatch.setenv`.
- Each module starts with a docstring explaining its method. Update it when the method changes.
- Index token categories through `pricing.CATS`, never a different order. Weights are per Opus
  token, relative to uncached input = 1.
- Model ids and prices live only in `pricing.py`. Model versions are separate models: a new one needs
  `PRICES`, `MODELS`, `PREVIOUS` and its own token row (`ROW_MODELS`, `row`, `windows.FACTOR_ROWS`,
  `fit.ROW_5_5`), and a place in both fits' designs and `fit_log.synthetic`.
- `statusline/rate-limit-log.sh` writes the columns that `collect`, `windows.parse_rate_log` and
  `windows.account_plans` read; change them together. Old logs lack the last (plan) column.
- `collect` must stay merge-only and idempotent: Claude Code deletes old transcripts, and the
  store is the only remaining copy. Don't drop or rename store sections without a migration in
  `store.load`.
- Tests build synthetic transcripts with the `conftest.py` helpers. Never read the real
  `~/.claude` or data directory from tests.

## Data and privacy

- The store and bootstraps hold the user's own usage; never copy them into the repository,
  fixtures, or commits, and don't commit real transcript excerpts.
- `collect` keeps token counts and metadata only, no message text or tool output. Keep it so.

## Results and constants

- The numbers in `README.md` ("Results") and `replay.FITTED_W` / `FITTED_MODEL_W` /
  `FITTED_FACTOR` come from running the tool on real data. Don't change them unless you have
  rerun `fit`/`fit-log`/`replay` on that data; when you do, update both and the date in the
  heading.
- Dated constants (`replay.SWITCH`, the 200K window switch) and thresholds
  (`windows.FABLE_SHARE`, `MIN_FABLE_WINDOWS`, `replay.MIN_COMPACTIONS`, `replay.IDLE_AFTER`,
  `IDLE_WINDOW`, `IDLE_GRID`) are part of the method described in the README; change them
  together with its "Method" section.

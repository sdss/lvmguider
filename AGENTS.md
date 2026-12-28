# AGENTS.md

## Mission

`lvmguider` acquires fields, guides, and focuses the telescopes of the SDSS-V Local Volume Mapper (LVM) at Las Campanas Observatory. It has two main parts:

- The guider, a [CLU](https://github.com/sdss/clu) AMQP actor. There is one instance per telescope (`lvm.sci.guider`, `lvm.spec.guider`, `lvm.skye.guider`, and `lvm.skyw.guider`). It exposes the autoguider (AG) cameras, extracts sources, determines an astrometric solution, and corrects the position of the telescope and the k-mirror.
- The co-adds, which combine the AG frames taken during a spectrograph exposure, measure their quality, and load the results to the database. They run in a separate process (`lvmguider coadds-watch`).

The guider is an `asyncio` application that moves telescopes every few seconds during the night, often without anybody watching. Correctness and safety matter more than convenience.

Keep changes small, correct, and consistent with the existing architecture. Prefer the least invasive fix that preserves the behaviour of the actor, the files, and the CLI.

## Project structure

- `src/lvmguider/__init__.py` — Version, logger, and the global configuration (`config`). When the actor starts, its configuration file is merged into this object.
- `src/lvmguider/__main__.py` — The `lvmguider` command line interface (`click`).
- `src/lvmguider/actor/` — The actor (`actor.py`), which keeps the status, and its commands (`commands/`, one module per command or group of commands). New commands must be imported in `actor/__init__.py`.
- `src/lvmguider/guider.py` — The `Guider` class. `guide_one()` runs one iteration of acquisition or guiding.
- `src/lvmguider/cameras.py` — The `Cameras` class: exposes the cameras, extracts the sources, and updates the files.
- `src/lvmguider/focus.py` — The `Focuser` class: focus sweeps and focus as a function of temperature.
- `src/lvmguider/maskbits.py` — `GuiderStatus`, the bits of the status of the guider.
- `src/lvmguider/extraction.py` — Source extraction and FWHM, using `sep`.
- `src/lvmguider/astrometrynet.py` — Wrapper for the `solve-field` command from astrometry.net.
- `src/lvmguider/transformations.py` — Coordinate transformations (AG camera to full frame, RA/Dec to motor axes) and astrometric solutions using astrometry.net or Gaia.
- `src/lvmguider/dataclasses.py` — Containers for the solutions and the data of the frames, which also read them from files.
- `src/lvmguider/coadd.py`, `src/lvmguider/plotting.py` — Co-added frames and their QA plots.
- `src/lvmguider/tools.py` — Helpers for files, the database, photometry, and staggering the exposures.
- `src/lvmguider/etc/` — Default configuration (`lvmguider.yml`), and the names, types, and descriptions of the FITS keywords and table columns (`datamodel.yml`).
- `scripts/` — Standalone operational scripts (not part of the package). They process everything in `/data` and write to the database.
- `tests/` — `pytest` tests, which run the real code against a simulated telescope (see [Tests](#tests)).
- `typings/` — Minimal stubs, used by `ty`, for packages without usable types (`astropy`, `sep`).
- `docker/` — Image used to deploy the actors. It installs the versions in `uv.lock`, and includes astrometry.net.
- `docs/sphinx/` — Sphinx documentation.
- `pyproject.toml` — Package configuration, dependencies, and `ruff`, `ty`, and `pytest` settings. Dependencies are managed with `uv` (`uv.lock`).

## Interfaces and external services

- The actor commands `lvm.<telescope>.agcam` (cameras, from `lvmcam`), `.pwi` (telescope), `.km` (k-mirror), `.foc` (focuser), and `.telemetry` (bench temperature).
- [`lvmgort`](https://github.com/sdss/lvmgort) sends commands to the guider and depends on their names, options, and keywords, and on the bits of `GuiderStatus`.
- `lvmcam` writes the raw frames, `/data/agcam/<SJD>/lvm.<telescope>.agcam.<camera>_<frameno>.fits`, with the extensions `RAW` and `PROC`. The guider updates `PROC` and writes the sources as `.parquet`, and `lvm.<telescope>.guider_<frameno>.fits`. The frame numbers restart every night.
- The co-adds are written to `/data/agcam/<SJD>/coadds`. The data reduction pipeline ([`lvmdrp`](https://github.com/sdss/lvmdrp)) reads them.
- The `lvmopsdb` and `catalogdb` schemas (PostgreSQL) store the measurements and the Gaia sources. Each solved frame queries Gaia.
- astrometry.net needs `solve-field` in the path and index files in `/data/astrometrynet`.

## Working rules

- Preserve backwards compatibility of the actor commands and keywords, the configuration, the names, keywords, and columns of the files, and the database tables unless a task explicitly requires a breaking change.
- Tables are `polars` data frames. Do not use `pandas`, which is only installed because `seaborn` needs it. Create them with `dataframe_from_model()`, which sets the columns and types of the data model. Missing values are always null, never NaN, in the tables, the files, and the database.
- Do not use data frames in a process created with a fork: `polars` can hang. Use `create_pool()` in `coadd.py`.
- New FITS keywords and table columns must be added to `src/lvmguider/etc/datamodel.yml`. New columns also need a change in the database, which is done outside this repository.
- Never change the logic that moves the telescope, the k-mirror, or the focuser (offsets and their sign, PID terms, limits, tolerances, transitions between acquisition and guiding, retries) without calling it out explicitly.
- The k-mirror cannot apply negative corrections. Rotation is applied before, and not at the same time as, the RA/Dec correction, except in the first iteration. This is deliberate.
- Each telescope runs its own actor with its own process and configuration. They only share the clock, which is used to stagger the exposures. Keep the code working for the four telescopes: `spec` has a single camera and no k-mirror corrections in the co-adds.
- Do not hardcode values that belong in the configuration, such as thresholds, tolerances, and paths.
- Do not block the event loop. Run blocking or CPU-heavy work with `run_in_executor()`. Functions that run in an executor cannot use the actor or the command.
- In the guide loop the files and the database are updated during the next exposure, in order, with `Cameras.updates`. Any code that ends the loop, or that needs those files, must wait for it first with `await cameras.updates.wait()`.
- Setting `actor.status` outputs the status; `actor._status` changes it silently. Use the latter for the intermediate steps when changing several bits.
- The pixels of the detections (`sep`) start at zero, but those of astrometry.net and the WCS follow the FITS standard and start at one. Use an origin of 0 to convert between a WCS and detections, and do not add other offsets. In files written by 0.9.0 and earlier, the WCS from astrometry.net (`WCSMODE='astrometrynet'`) is shifted by 1.5 pixels in each axis.
- Do not run code that connects to the actors or the database, or the scripts in `scripts/`, unless explicitly asked. At the observatory it controls real hardware.
- Avoid unrelated refactors or broad cleanup in the same patch.
- Add or update tests for any bug fix or feature change that affects runtime behaviour. Tests must not require RabbitMQ, a database, astrometry.net, `/data`, or any hardware.
- New and changed code should aim for full test coverage. This is not a blocking requirement, but the coverage should not decrease.
- Keep tests fast and independent of each other. Mock long waits.
- The tests follow the same formatting, linting, and type checking rules as the package. Do not exclude `tests/` from `ruff` or `ty`.
- Match the surrounding style and naming conventions of the file being edited.
- New Python files start with the same header as the existing files, followed by `from __future__ import annotations`.
- `lvmguider` requires Python 3.12 or newer, and is tested up to Python 3.15.
- Add dependencies with `uv add` (or `uv add --group <group>`) and keep `uv.lock` in sync. Declare the packages that are imported directly: the image does not include the development dependencies, which can hide that one is missing. Do not upgrade unrelated packages in the lockfile, since those are the versions that are deployed.
- In actor commands and in the code that they run, report to the user through the command (`command.info()`, `command.warning()`, `command.fail()`, etc.) Elsewhere use `lvmguider.log`.

### Git and GitHub workflow

- Do not commit or push anything without explicit permission.
- Unless explicitly asked, commit the changes directly to main, but do not commit and push in one action, since the user may change their mind and want to open a PR with the just committed changes.
- Try to follow the 72/80 rule for commit messages. It's OK to go a bit over 72 (but ideally no more than 80 characters) if necessary for clarity.
- Keep PR titles reasonably short (ideally no more than 60 characters but more if needed for clarity).
- Use the `gh` CLI for all GitHub interactions.
- When asked to work on an issue, assign it to the user, and create a branch prefixed with the type and issue number (for example `fix/42-short-description` or `feat/42-short-description`).
- Reference the issue number in commit messages, and include `Closes #42` (or `Fixes #42`) in the PR description so that GitHub links and closes the issue on merge.
- Pushing to `main` updates the `latest` image, and pushing to a PR builds an image with the name of the branch, which can be used to test it on site.

### Maintaining the CHANGELOG.md file

- The second level header is the release version, in the format `## <version> - <release-date>` (for example `## 0.9.0 - December 27, 2026`). Possible subsections, in this order, are:
  - `### 💥 Breaking changes` for breaking changes.
  - `### 🚀 New` for new features.
  - `### ✨ Improved` for improvements on existing features.
  - `### 🔧 Fixed` for bug fixes.
  - `### ⚙️ Engineering` for behind-the-scenes changes that do not affect the user (packaging, linting, build system, etc.)
- Changes to the currently untagged version go under `## Next release`.
- Use `*` for the list items, as in the rest of the file.
- When opening a PR for a change, the change must be preceded by a link to the PR in the format `* [#<PR-number>](https://github.com/sdss/lvmguider/pull/<PR-number>): <text describing the change>`. Use full links, not bare `#<PR-number>` references. If a change comes from several PRs, link all of them, separated by commas.
- If a PR has multiple changes in the same subsection, list the PR once followed by a nested list with one sub-item per change.
- Keep the entries short, with items with PR numbers on top and ordered by PR.
- Always keep the Markdown files properly formatted and linted. Do not hard-wrap lines.

### Tagging

- When asked to tag, always confirm with the user if you do not receive a tag version or a semantic part to update (for example `Tag a new minor version`). The tag name should NOT be prefixed by a `v`. Update the version in `pyproject.toml` (and `uv.lock`), and update `CHANGELOG.md` by converting the `Next release` section to the released format. Commit as `Release <version>`.
- After tagging and pushing, bump the version to the next alpha release using PEP 440 format (e.g., from `0.9.0` bump to `0.9.1a1`) with a commit message `Bump version to <version>`. Do not add the `Next release` header in the `CHANGELOG` until the first change.
- Pushing a tag triggers the release workflow, which creates the GitHub release from `CHANGELOG.md` and publishes the package to PyPI, and the Docker workflow, which builds the image with that tag. The release workflow does not accept alpha, beta, or release candidate versions.

## Tests

The tests run the real code against a simulation of everything that is outside of the package, in `tests/simulation.py`: the sky (`Sky`, with stars and the errors in the pointing, rotation, and focus of the telescope), the actors (`SimulatedLVM`, which moves the simulated telescope and writes the frames), `solve-field` (`SolveField`), and the database (`SimulatedDatabase`, which uses SQLite). Prefer changing the state of the simulation (for example, `sky.ra_error = 20`, `sky.cloudy = True`, or `lvm.failures["pwi offset"] = 1`) to patching the internals of a function.

- `tests/conftest.py` defines the fixtures. Those that isolate the tests are always used: there is no network, `/data` is a temporary directory, the configuration is restored, and time is simulated. `asyncio.sleep()` returns immediately but the clock advances.
- `actor` is a guider actor connected to the simulation. Send it commands with `command = await actor.invoke_mock_command("guide 85 -50 --one")` and wait for them with `await command`. `command` is a simpler replacement to call methods directly.
- `exposure` is a copy of the frames taken during a spectrograph exposure, and `coadded` the result of co-adding them. The latter is shared: do not modify it.
- `tests/data` has reference tables from the same simulated exposure. `tests/test_tables.py` checks that the format and values of the files do not change. Update them only if a change is intended, after checking the differences in each column.
- The simulated actors and database are written from their use in this package. If the commands, keywords, or tables of the real ones change, the tests will not notice.

Tests that describe the correct behaviour but fail due to a known bug are marked with `@bug("reason")`, from `tests/markers.py`. It is a strict `xfail`: when the bug is fixed the test fails until the mark is removed, so remove it in the same change. Use `uv run pytest -rx` to list the known bugs, and `--runxfail` to run them as normal tests and see how they fail. Do not write a passing test for a behaviour that is known to be wrong. Comments that start with `Behaviour decision` indicate that the current behaviour is tested but it may not be intended.

## Validation commands

Install the package and the development dependencies with `uv sync`. Then run the smallest relevant validation for the scope of the change. Typical commands:

- `uv run pytest -n 4 --dist loadgroup` (add `--no-cov` to disable coverage; `loadgroup` keeps the tests of the co-adds in the same worker, since their data is slow to create)
- `uv run pytest -rx` (lists the known bugs)
- `uv run ruff check .`
- `uv run ruff format --check .`
- `uv run ty check`
- `uv run sphinx-build -b html docs/sphinx docs/sphinx/_build/html` (if the documentation changed)

If a `ty` diagnostic cannot be fixed, silence it on that line with `# ty: ignore[<rule>]` and a comment explaining why.

## Before finishing

- Verify the relevant checks pass before claiming completion.
- Summarise the verification commands and outcomes in the final response.
- Keep commit messages and PR summaries focused on the behaviour that changed.

## Communication expectations

- Be explicit about assumptions when something is ambiguous.
- Call out risk or edge cases when a fix changes observable behaviour, especially anything that moves the telescopes or changes the files and the database.
- If a task is blocked by missing context, ask for the required information instead of guessing.

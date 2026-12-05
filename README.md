# 🏎️ F1 Telemetry Dashboard

Interactive Formula 1 telemetry and race-strategy dashboard built with Streamlit — compare any two drivers' fastest laps channel-by-channel, see who's faster through every corner, replay a race's tyre strategy, and quantify tyre degradation with a fuel-corrected linear model. Built entirely on real, free F1 session data.

**Live app:** _[add your Streamlit Community Cloud URL here]_

## Screenshots

_[add a GIF or screenshots of the five tabs here]_

## What it does

The app has five tabs, all driven by the same sidebar (year → Grand Prix → session → two drivers):

- **Lap Comparison** — Speed, throttle, brake, gear and RPM for two drivers' laps (fastest lap by default, or pick any lap), stacked on a shared distance axis, plus a cumulative delta-time chart showing exactly where one driver gains or loses time on the other. Team-colored traces, with an automatic shade shift when both drivers are teammates.
- **Track Map** — The circuit traced from real telemetry coordinates, colorable by speed, gear or throttle/brake. Corner numbers come from the same circuit reference data the official F1 viewer uses, with an algorithmic fallback (local speed minima) when that isn't available. A second view splits the lap into 40 mini-sectors and colors each by whichever of the two selected drivers crossed it fastest.
- **Race Strategy** — Tyre stint bars for the full grid (compound-colored), a per-driver lap time chart with a toggle to hide pit laps and safety-car/VSC laps so the scale isn't distorted, a pit-stop table, and race position per lap (P1 at the top).
- **Tyre Degradation** — Lap time vs. tyre age per stint, with a fitted linear degradation trend (seconds lost per lap) and a configurable fuel-effect correction, explained in the tab itself.
- **Corner Analysis** — Turn-by-turn comparison of the same two drivers (or, in team mode, each team's fastest driver): a zoomed speed/throttle/brake view around a configurable ± window (default 150 m) with the corner marked, entry/braking/apex/throttle-pickup/exit metrics side by side, an automatic plain-English insight, a track map with every corner colored by who gains time there (click a corner marker or use the dropdown), and a sortable per-corner summary table. Example insight: *"VER gets back to full throttle 67 m earlier and carries 18 km/h more on exit, gaining 0.02s in this corner."* Differences below a minimum threshold are called out as marginal rather than overstated.

## Tech stack

- **Python 3.11**
- **[OpenF1](https://openf1.org)** — free, no-auth-required F1 timing/telemetry data (2023–present)
- **[MultiViewer circuit API](https://api.multiviewer.app)** — official corner numbering
- **Streamlit** — UI and app framework
- **Plotly** — interactive charts
- **pandas / numpy** — data wrangling and numerical work
- **SciPy** — peak detection for the corner-detection fallback
- **pytest** — unit tests for the analysis layer

### Why OpenF1 instead of FastF1?

The original plan for this project was FastF1, the standard Python library for F1 data analysis. Partway through building it, I found that **as of October 15, 2026, Formula 1 locked its live-timing archive behind a paid F1TV subscription** — the data source FastF1 depends on for lap and telemetry data. Every FastF1 call without F1TV credentials now returns `401 Unauthorized`, regardless of season (I confirmed this against 2018, 2021, 2023 and 2024 data).

Rather than ship a demo that only works with a paid account, I rebuilt the data layer on **OpenF1**, a free community-run API that mirrors the same underlying telemetry (speed, throttle, brake, gear, RPM, car position) without any login, from the 2023 season onward. FastF1 isn't used anywhere in this project.

## How to run locally

```bash
git clone <this-repo-url>
cd f1-telemetry-dashboard
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. The first time you open a session that isn't pre-cached (see below), fetching telemetry for two drivers takes a few seconds — subsequent clicks are instant thanks to caching.

### Running the tests

```bash
pip install pytest
pytest tests/
```

## What I learned / engineering concepts

- **Delta time via distance interpolation.** Two drivers' telemetry arrives as different numbers of samples at different distances along the lap, so they can't be compared index-by-index. Both laps' `Time` channel is linearly interpolated onto a shared, evenly-spaced distance grid (`np.interp`), and the delta at each point is simply `time_B − time_A`. This is also what makes the 5-channel comparison chart and the sector-dominance map correct — every channel is resampled onto the same axis before it's plotted or compared.
- **Distance from speed.** OpenF1 doesn't publish a distance channel, so it's derived by trapezoidal integration of the speed trace over time — meaningfully more accurate than a left/right-rectangle sum at typical ~4 Hz sampling, and it's what every other distance-based computation in the app (interpolation, delta time, corner detection) is built on.
- **Tyre degradation ≠ raw lap time trend.** Lap times fall through a stint partly from genuine tyre wear and partly because the car is burning fuel and getting lighter — ignore the second effect and a car can look like its tyres are *improving*. A configurable `seconds-per-lap` constant is added back onto each lap before fitting the degradation line, isolating the wear trend. It's a simple linear approximation, not a physical fuel model, and the tab says so.
- **Real data is inconsistent, and that's worth designing for.** Several bugs surfaced only against live data, not in unit tests: OpenF1's pit-stop lap numbers are off-by-one from the following stint's `lap_start` in some sessions but not others (the pit-stop table is now derived from stint transitions instead, with duration as a best-effort lookup); safety-car/VSC periods are logged as `category == "SafetyCar"` messages with no `flag` value at all (caution-lap detection now sweeps both signal types chronologically into time windows); and a handful of telemetry samples can have no `(X, Y)` fix at all (a `merge_asof` tolerance miss) — left in, a single `NaN` silently "wins" a nearest-point search (any comparison against `NaN` is `False`), which shifted the Corner Analysis tab's corner markers by over 100 m along the lap before being filtered out. All were caught by running the app against real sessions, not by the test suite.
- **A circuit's "corner" position is a reference point, not the apex.** The Corner Analysis tab locates each corner's distance-along-lap by nearest-(X, Y)-match against a reference lap, since the official corner reference and the telemetry don't share a distance axis — but the resulting marker is a geometric reference point (whatever MultiViewer or FastF1's own circuit info consider "the corner"), not necessarily the exact minimum-speed sample. A fixed analysis window around that marker, rather than searching for the literal apex first, keeps entry/exit metrics meaningfully comparable between two drivers who may hit their true apex a few meters apart.

## Roadmap

- **Monte Carlo strategy simulator** — simulate thousands of possible stop-and-compound combinations against the fitted degradation curves to estimate the optimal strategy and its sensitivity to safety-car timing.
- **Lap time simulator** — given a chosen setup (fuel load, tyre compound/age, track), estimate a predicted lap time by composing sector-level speed/time models instead of only ever replaying laps that were actually driven.
- **Multi-driver track map** — extend sector dominance beyond two drivers to the full grid, for a session-wide "who owns this corner" view.

## Deploying to Streamlit Community Cloud

1. Push this repo to GitHub (already done if you're reading this on GitHub).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **"New app"**, pick this repository and the `main` branch, and set the main file path to `app.py`.
4. Leave the Python version as 3.11 (set via `runtime.txt`/the Advanced settings if Streamlit Cloud asks) and click **Deploy**.
5. First boot installs `requirements.txt` and starts the app — this takes a minute or two. After that, any session covered by `data/precache/` (see below) loads instantly since no OpenF1 calls are needed for it.
6. Every push to `main` redeploys automatically.

### About the pre-cached demo sessions

`scripts/precache.py` downloads and flattens a handful of complete race sessions into `data/precache/<slug>/*.parquet`, which `src/data_loader.py` reads before ever calling OpenF1. This repo ships with three pre-cached 2026 races (Las Vegas, São Paulo, Mexico City) so the demo opens fast without waiting on a live fetch. Picking any other year/Grand Prix/session in the sidebar falls back to fetching live from OpenF1 as normal — slower on first load, then cached for the rest of the session via `st.cache_data`.

To refresh or add sessions to the pre-cache:

```bash
source .venv/bin/activate
python scripts/precache.py   # edit SESSIONS_TO_CACHE at the top of the file first
git add data/precache/
git commit -m "Refresh pre-cached demo sessions"
```

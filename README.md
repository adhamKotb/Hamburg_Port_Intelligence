# Hamburg Port Logistics Intelligence

An end-to-end logistics intelligence pipeline built on real, public AIS
vessel-tracking data from the Port of Hamburg and the Elbe approach.

Turns 352,922 raw vessel-position pings into reconstructed port events,
exploratory traffic insights, explainable anomaly flags, and a supervised
ML model that predicts reported vessel type from movement behavior alone.

**Dataset window:** 2026-06-20 to 2026-07-04
**Raw captures:** 13 JSONL files collected via AISstream.io
**Reconstructed events:** 14,341
**Usable labeled vessels (ML):** 899

> All analysis uses publicly broadcast AIS maritime safety data.
> This is aggregate operational pattern analysis for portfolio demonstration.
> No named vessel tracking or surveillance framing is used.

## What Raw AIS Contains

AIS messages mix relatively reliable movement telemetry with self-reported
static and voyage fields:

- `MMSI` / `UserID`: vessel radio identifier. Usually stable, but it can be
  reused, misconfigured, or shared incorrectly, so later stages should not treat
  it as a perfect vessel identity.
- `Latitude`, `Longitude`: GPS-derived position. Usually the most useful field
  for event reconstruction, but individual pings can be missing, delayed, or
  impossible because of receiver and transponder issues.
- `Sog`: speed over ground in knots. Useful for detecting movement versus dwell,
  but near-zero speed can mean anchored, berthed, waiting, or just maneuvering.
- `Cog`: course over ground. Useful for trajectory stability, but noisy at very
  low speeds.
- `TrueHeading`: bow direction. It can be unavailable or set to sentinel values,
  so it is weaker than position and course for early analysis.
- `NavigationalStatus`: underway, at anchor, moored, and similar states. Helpful,
  but manually selected or equipment-dependent, so it should support event logic
  rather than define events by itself.
- `Timestamp` / `time_utc`: AIS report time or AISstream receiver metadata time.
  We also store our own `received_at_utc` to debug stream delays.
- `Name`, `Type`, `CallSign`, dimensions, `Destination`, `Eta`: static/voyage
  data. Vessel type is useful as a supervised label later, while destination and
  ETA are notoriously messy because crews often leave stale values, abbreviate
  ports inconsistently, or do not update the fields.

## AISstream Setup

1. Go to <https://aisstream.io>.
2. Sign in with a supported account.
3. Create an API key from the API keys page.
4. Store it locally as `AISSTREAM_API_KEY` or put it in a private `.env` file.

AISstream uses one WebSocket endpoint:

```text
wss://stream.aisstream.io/v0/stream
```

After opening the socket, the client sends a JSON subscription containing:

- `APIKey`: your key.
- `BoundingBoxes`: one or more `[[lat, lon], [lat, lon]]` corner pairs.
- `FilterMessageTypes`: optional AIS message types to reduce volume.
- `FiltersShipMMSI`: optional MMSI allow-list, not used here because we want
  aggregate port traffic.

The collector subscribes immediately after connecting because AISstream closes
connections that do not subscribe quickly.

## Hamburg Bounding Boxes

The default collector uses one union box:

```python
[
    [[53.42, 8.55], [53.95, 10.25]],
]
```

This captures the lower Elbe approach toward Hamburg plus the Hamburg port
basin and nearby river traffic. Capturing part of the approach channel matters
because an arrival is not just "first ping inside the port". Later stages need
context before the port boundary to distinguish inbound approach, anchorage or
waiting, berth dwell, and departure.

Tradeoff: this rectangle includes land and some non-port traffic; the
alternative is tighter polygon filtering after capture, which is better for
analysis but not available directly in AISstream subscriptions. The earlier
two-box subscription can still be tested with `--bbox-mode hamburg-split`, but
the single union box is simpler and less brittle for a beta WebSocket API.

## Run Stage 1

Install dependencies:

```powershell
python --version  # use Python 3.10+
python -m pip install -r requirements.txt
```

Set your API key:

```powershell
$env:AISSTREAM_API_KEY = "your-key-here"
```

Run a 30-minute smoke test:

```powershell
python scripts/collect_aisstream.py --duration-min 30
```

The collector defaults to `--subscription-mode auto`. It first tries the
original two-box subscription that produced the first successful captures, then
falls back to compatible variants if AISstream opens the socket but sends no
initial messages.

Run live/background collection with rotated raw files:

```powershell
python scripts/collect_aisstream.py --continuous --rotate-hours 6
```

This keeps collecting until you stop it with `Ctrl+C`. It starts a new JSONL
file every 6 hours, which is easier to inspect and safer than one giant file.

Run a single longer collection window:

```powershell
python scripts/collect_aisstream.py --duration-min 720
```

`720` minutes is 12 hours. This is simpler than continuous mode when you know
how long the machine will stay awake.

If the collector connects but no raw file starts growing, first let the default
auto mode try its fallback subscription variants. For a short recovery test:

```powershell
python scripts/collect_aisstream.py --duration-min 10 --subscription-mode auto --first-message-timeout-sec 60
```

You can also run a short subscription debug test without file writing:

```powershell
python scripts/probe_aisstream.py --diagnose --timeout-sec 30
```

If this receives messages, the WebSocket and API key are working and the issue
is likely the message-type filter. If it connects but receives nothing, check
the older split-box subscription:

```powershell
python scripts/probe_aisstream.py --timeout-sec 60 --bbox-mode hamburg-split --all-message-types
```

If both Hamburg modes time out, run one short global probe. Do not leave global
mode running because it can be high volume:

```powershell
python scripts/probe_aisstream.py --timeout-sec 20 --bbox-mode global
```

If global works but Hamburg does not, AISstream is reachable but not currently
delivering messages for the Hamburg subscription. If global also times out,
check the AISstream dashboard/API key status and retry the network test:

```powershell
Test-NetConnection stream.aisstream.io -Port 443
```

Summarize a captured file:

```powershell
python scripts/summarize_raw_ais.py data/raw/aisstream_hamburg_YYYYMMDD_HHMMSSZ.jsonl
```

## Longer Collection Plan

For meaningful event reconstruction, collect in the background for at least
7 days. For stronger supervised vessel-type features and weekday/weekend
patterns, 2-4 weeks is better. With a 5-8 hour weekly study budget, let the
collector run unattended while you spend hands-on time reviewing summaries,
checking data quality, and improving robustness.

On Windows, a practical unattended setup is a scheduled task that starts the
collector at login or once per day with an 8-24 hour duration. Keep one JSONL
file per run so corrupted or interrupted sessions do not affect the whole
dataset.

## Stage 3 EDA Outputs

Stage 3 exploratory analysis is saved in:

- `docs/stage3_eda.md`
- `data/processed/stage3/anchorage_wait_duration.png`
- `data/processed/stage3/anchorage_wait_duration.svg`
- `data/processed/stage3/berth_dwell_duration.png`
- `data/processed/stage3/berth_dwell_duration.svg`
- `data/processed/stage3/stationary_events_by_hour.png`
- `data/processed/stage3/stationary_events_by_hour.svg`
- `data/processed/stage3/stationary_events_by_vessel_type.png`
- `data/processed/stage3/stationary_events_by_vessel_type.svg`

The charts are generated with matplotlib and saved as PNG for easy sharing and
SVG for scalable portfolio use. They are intentionally labeled as reconstructed
AIS proxy events. The current dataset is useful for exploration, but not long
enough for weekly traffic-pattern claims.

## Stage 4 Anomaly Detection Outputs

Stage 4 operational pattern flags are saved in:

- `docs/stage4_anomaly_detection.md`
- `data/processed/stage4/anomalies.csv`
- `data/processed/stage4/anomaly_summary.csv`
- `data/processed/stage4/type_baselines.csv`
- `data/processed/stage4/anomaly_counts.png`
- `data/processed/stage4/anomaly_counts.svg`

Run Stage 4 after refreshing Stage 2:

```powershell
python scripts/reconstruct_events.py
python scripts/stage4_anomaly_detection.py
```

These are explainable rule/statistical review flags for portfolio
demonstration. They are not claims of wrongdoing, and the public report uses
anonymous vessel keys rather than named-vessel framing.

## Stage 5 Supervised ML Outputs

Stage 5 predicts self-reported AIS vessel type from behavior-only features:

- `docs/stage5_vessel_type_ml.md`
- `data/processed/stage5/vessel_behavior_features.csv`
- `data/processed/stage5/model_comparison.csv`
- `data/processed/stage5/classification_report_movement_tree.csv`
- `data/processed/stage5/classification_report_movement_forest.csv`
- `data/processed/stage5/disagreements_best_movement_model.csv`
- `data/processed/stage5/confusion_matrix_movement_tree.png`
- `data/processed/stage5/feature_importance_movement_tree.png`

Run it after refreshing reconstructed events:

```powershell
python scripts/reconstruct_events.py
python scripts/stage5_vessel_type_ml.py
```

The primary baseline is a shallow decision tree using movement-only features.
A random forest is included only as a stronger comparison, and draught is
reported separately because it is physically meaningful but close to a vessel
type shortcut.

## Rebuild Processed Outputs

After adding new raw AIS files, rebuild the processed portfolio outputs with:

```powershell
python scripts/run_pipeline.py
```

This runs Stage 2 through Stage 5 in order:

1. reconstruct events from raw AIS pings
2. regenerate Stage 3 EDA charts/report
3. regenerate Stage 4 anomaly flags/report
4. regenerate Stage 5 supervised ML outputs/report

Preview the commands without running the full pipeline:

```powershell
python scripts/run_pipeline.py --dry-run
```

Run only one stage when iterating:

```powershell
python scripts/run_pipeline.py --only stage5
```

Each successful full run writes a small log file to
`data/processed/pipeline_runs/`.

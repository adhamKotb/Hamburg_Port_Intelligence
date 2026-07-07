# Stage 3: Exploratory Analysis of Reconstructed AIS Events

This analysis uses reconstructed Stage 2 events from the real AISstream captures in `data/raw/`.
It is exploratory only: no modeling, no anomaly scoring, and no claims beyond the observed collection windows.

## Collection Coverage

- Event start range: `2026-06-20T17:03:55.886140+00:00` to `2026-07-04T13:39:16.365078+00:00`.
- Local collection dates represented in reconstructed events: 2026-06-20, 2026-06-21, 2026-06-24, 2026-06-25, 2026-06-26, 2026-06-27, 2026-06-28, 2026-06-29, 2026-06-30, 2026-07-01, 2026-07-02, 2026-07-03, 2026-07-04.
- Local start-hour buckets represented: 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23.

The dataset is not long enough for weekly pattern claims. It covers two weekend collection windows, not a full operating week.

## Charts

### Anchorage / Waiting Duration

![Anchorage wait duration distribution](../data/processed/stage3/anchorage_wait_duration.png)

**Meaning:** We reconstructed 5009 anchorage/waiting-like episodes. The median wait episode was 9.03 minutes, while the 90th percentile was 30.02 minutes. Most inferred waits are short, but the long right tail shows that some vessels or service craft stayed nearly stationary much longer within the observed windows.

**Caveat:** These are low-speed AIS episodes outside the berth proxy, not official anchorage records. A long wait can also be caused by sparse pings or a vessel operating locally at very low speed.

### Berth-like Dwell Duration

![Berth dwell duration distribution](../data/processed/stage3/berth_dwell_duration.png)

**Meaning:** We reconstructed 6284 berth-like dwell episodes. The median berth-like episode was 21.82 minutes, with a 90th percentile of 64.33 minutes. Berth-like episodes are generally longer than waiting-like episodes, which is directionally sensible: vessels that are stopped inside the port proxy tend to remain stopped for longer.

**Caveat:** This is not berth allocation data. The rough rectangle can include waterways, service areas, and repeatedly stationary harbor craft, so this should be read as `berth-like dwell`, not certified berth occupancy.

### Stationary Events by Local Hour

![Stationary events by local hour](../data/processed/stage3/stationary_events_by_hour.png)

**Meaning:** The hour-of-day chart shows when reconstructed stationary episodes started during our observed windows, split into waiting-like and berth-like events. The concentration between local afternoon and evening mostly reflects when we collected data, not necessarily when Hamburg port activity is highest.

**Caveat:** We do not have enough coverage to claim a daily pattern. Hours with zero events are mainly unobserved hours, not evidence that the port was inactive.

### Stationary Events by Vessel Type

![Stationary events by vessel type](../data/processed/stage3/stationary_events_by_vessel_type.png)

**Meaning:** The most common vessel-type category among stationary events was `Passenger` with 2989 events. This is a useful reminder that the dataset is not just large cargo ships; local passenger, tug, service, and other harbor traffic contribute heavily to reconstructed stationary behavior.

**Caveat:** Only 10099 of 11293 stationary events had a non-unknown AIS type category, and AIS type is self-reported. The type breakdown is informative, but it is not a perfect registry of vessel classes.

## Summary Tables

- `duration_summary.csv`: wait and berth duration summary statistics.
- `stationary_events_by_hour.csv`: stationary event counts by local hour.
- `stationary_events_by_vessel_type.csv`: stationary event counts by AIS vessel type category.
- Each chart is saved as both `.png` for easy sharing and `.svg` for scalable portfolio use.

## Non-obvious Finding

The non-obvious finding is how many stationary episodes are associated with small/service-vessel names and repeated short low-speed segments, not just obvious large cargo-port calls. That suggests our current heuristics are detecting local harbor operating behavior as much as deep-sea port-call behavior.

## Main Limitation

The largest limitation is collection coverage. We have real data, but it is not continuous across a full week, and Stage 2 berth detection uses a rough rectangle rather than official berth polygons. The charts are therefore credible exploratory evidence, not final operational metrics.

## Why Honest Caveats Matter

A technical audience will trust a chart more when it clearly says what the data can and cannot support. In this project, honest labels such as `proxy berth event`, `observed collection window`, and `AIS self-reported vessel type` are more credible than polished visuals that hide uncertainty.

## Confidence Snapshot

- medium: 6294 stationary events
- low: 4999 stationary events

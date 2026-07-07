# Stage 4: Rule-Based and Statistical Anomaly Detection

This stage applies the same explainable-validation mindset as a rule-based invoice anomaly project, but the records are reconstructed vessel movement events instead of invoice lines.

The scope is **operational pattern flagging for portfolio/demonstration purposes**. These flags are not claims of wrongdoing, and this project does not attempt sanctions monitoring, illicit-activity detection, or surveillance of specific named vessels.

## Conceptual Bridge

In your thesis, `expected` meant the billing behavior allowed by business rules: valid rates, valid charge combinations, and internally consistent invoice records. Here, `expected` means movement behavior derived from the observed AIS distribution and simple maritime context: how long similar self-reported vessel types usually wait, how long berth-like dwell usually lasts, and whether low-speed movement is consistent with location and AIS navigational status.

That distinction matters: we are not hard-coding arbitrary claims such as `all waits over 30 minutes are bad`. We first build baselines from the real Stage 2/3 data, then flag records that sit outside those baselines.

## Rules Implemented

| Anomaly type | Method | Why this method fits |
| --- | --- | --- |
| `LONG_ANCHORAGE_WAIT_BY_TYPE` | IQR outlier by AIS vessel type, falling back to global baseline when type samples are small | Wait times are right-skewed, so IQR is more robust than z-score. |
| `LONG_BERTH_DWELL_BY_TYPE` | IQR outlier by AIS vessel type, falling back to global baseline when type samples are small | Berth-like dwell also has a long tail; IQR keeps a few huge dwell episodes from defining normal. |
| `OPEN_WATER_LOW_SPEED_WITH_TRANSIT_STATUS` | Deterministic rule | This is an explainable consistency rule: low speed outside the berth proxy is less expected when AIS status does not report anchor/moored/restricted. |
| `ETA_ACTUAL_ARRIVAL_MISMATCH` | Deterministic threshold on plausible short-horizon Hamburg-like ETA records | AIS ETA is self-reported and sparse, so a clear hours-based difference is easier to audit than a learned model at this stage. |

Tradeoff: we use simple geographic proxies and self-reported AIS type because we do not have official berth polygons, route plans, or port-call records. The alternative would be GIS-grade operational logic, which would be more accurate but unavailable for this portfolio project.

## Data Used

- Stage 2 events read: 14341
- Stationary events considered: 11293
- Raw AIS files scanned: 13
- ShipStaticData messages scanned for ETA: 58703
- Usable non-zero ETA messages: 37421
- Hamburg-like destination ETA messages: 20426
- Plausible short-horizon Hamburg ETA messages: 4626
- ETA records matched to reconstructed arrivals: 31

## Results

![Anomaly counts](../data/processed/stage4/anomaly_counts.png)

The detector flagged 1062 operational pattern records. These are review cues, not confirmed operational problems.

### Summary by Type

| anomaly_type | method | severity | count |
| --- | --- | --- | --- |
| ETA_ACTUAL_ARRIVAL_MISMATCH | deterministic threshold | high | 8 |
| ETA_ACTUAL_ARRIVAL_MISMATCH | deterministic threshold | low | 7 |
| ETA_ACTUAL_ARRIVAL_MISMATCH | deterministic threshold | medium | 14 |
| LONG_ANCHORAGE_WAIT_BY_TYPE | IQR outlier | high | 126 |
| LONG_ANCHORAGE_WAIT_BY_TYPE | IQR outlier | low | 174 |
| LONG_ANCHORAGE_WAIT_BY_TYPE | IQR outlier | medium | 110 |
| LONG_BERTH_DWELL_BY_TYPE | IQR outlier | high | 99 |
| LONG_BERTH_DWELL_BY_TYPE | IQR outlier | low | 231 |
| LONG_BERTH_DWELL_BY_TYPE | IQR outlier | medium | 149 |
| OPEN_WATER_LOW_SPEED_WITH_TRANSIT_STATUS | deterministic rule | high | 5 |
| OPEN_WATER_LOW_SPEED_WITH_TRANSIT_STATUS | deterministic rule | low | 110 |
| OPEN_WATER_LOW_SPEED_WITH_TRANSIT_STATUS | deterministic rule | medium | 29 |

### Example Flags

| anomaly_id | anomaly_type | severity | vessel_key | vessel_type | duration_minutes | threshold | evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ANOM_00003 | ETA_ACTUAL_ARRIVAL_MISMATCH | high | VESSEL_1490 | Cargo | 2828.65 | > 6.0 hours | Broadcast ETA 2026-06-22T13:00:00+00:00 differed from reconstructed arrival 2026-06-24T12:08:39.272205+00:00 by 47.14 hours. AIS ETA is self-reported, so this is a data-quality/prediction baseline flag. |
| ANOM_00006 | ETA_ACTUAL_ARRIVAL_MISMATCH | high | VESSEL_1314 | Cargo | 2656.11 | > 6.0 hours | Broadcast ETA 2026-06-22T16:00:00+00:00 differed from reconstructed arrival 2026-06-24T12:16:06.654566+00:00 by 44.27 hours. AIS ETA is self-reported, so this is a data-quality/prediction baseline flag. |
| ANOM_00013 | ETA_ACTUAL_ARRIVAL_MISMATCH | high | VESSEL_1405 | Cargo | 2638.2 | > 6.0 hours | Broadcast ETA 2026-06-26T15:15:00+00:00 differed from reconstructed arrival 2026-06-28T11:13:12.089892+00:00 by 43.97 hours. AIS ETA is self-reported, so this is a data-quality/prediction baseline flag. |
| ANOM_00094 | LONG_ANCHORAGE_WAIT_BY_TYPE | high | VESSEL_0924 | Dredging / underwater ops | 290.33 | 38.3 | anchorage/waiting episode lasted 290.33 minutes, above the vessel_type IQR threshold of 38.30 minutes. |
| ANOM_00327 | LONG_ANCHORAGE_WAIT_BY_TYPE | high | VESSEL_1148 | Cargo | 224.51 | 26.34 | anchorage/waiting episode lasted 224.51 minutes, above the vessel_type IQR threshold of 26.34 minutes. |
| ANOM_00041 | LONG_ANCHORAGE_WAIT_BY_TYPE | high | VESSEL_1009 | Passenger | 223.99 | 39.07 | anchorage/waiting episode lasted 223.99 minutes, above the vessel_type IQR threshold of 39.07 minutes. |
| ANOM_00566 | LONG_BERTH_DWELL_BY_TYPE | high | VESSEL_0745 | Towing | 399.51 | 115.58 | berth-like dwell episode lasted 399.51 minutes, above the vessel_type IQR threshold of 115.58 minutes. |
| ANOM_00541 | LONG_BERTH_DWELL_BY_TYPE | high | VESSEL_0838 | Other ship | 394.02 | 76.7 | berth-like dwell episode lasted 394.02 minutes, above the vessel_type IQR threshold of 76.70 minutes. |
| ANOM_00527 | LONG_BERTH_DWELL_BY_TYPE | high | VESSEL_0528 | Passenger | 367.51 | 61.74 | berth-like dwell episode lasted 367.51 minutes, above the vessel_type IQR threshold of 61.74 minutes. |
| ANOM_01023 | OPEN_WATER_LOW_SPEED_WITH_TRANSIT_STATUS | high | VESSEL_0717 | Other ship | 128.16 | >= 12.0 min and nearby SOG >= 5.0 kn | 94 consecutive low-speed pings outside the berth proxy for 128.16 minutes while AIS status was not anchor/moored/restricted; nearby max SOG was 8.80 kn. |

## Baseline Snapshot

The full baseline table is saved to `data/processed/stage4/type_baselines.csv`.

| event_type | vessel_type | baseline_scope | count | median_minutes | upper_threshold_minutes |
| --- | --- | --- | --- | --- | --- |
| ANCHORAGE_WAITING | ALL_TYPES | global | 5009 | 9.03 | 31.38 |
| ANCHORAGE_WAITING | Cargo | vessel_type | 631 | 8.98 | 26.34 |
| ANCHORAGE_WAITING | Diving ops | vessel_type | 33 | 11.98 | 27.82 |
| ANCHORAGE_WAITING | Dredging / underwater ops | vessel_type | 268 | 10.0 | 38.3 |
| ANCHORAGE_WAITING | Fishing | vessel_type | 45 | 10.63 | 39.5 |
| ANCHORAGE_WAITING | Other ship | vessel_type | 670 | 9.0 | 30.12 |
| ANCHORAGE_WAITING | Passenger | vessel_type | 661 | 10.5 | 39.07 |
| ANCHORAGE_WAITING | Pilot vessel | vessel_type | 188 | 12.66 | 42.28 |
| ANCHORAGE_WAITING | Pleasure craft | vessel_type | 107 | 9.02 | 24.78 |
| ANCHORAGE_WAITING | Port tender | vessel_type | 45 | 8.99 | 20.61 |
| ANCHORAGE_WAITING | Sailing | vessel_type | 31 | 6.03 | 13.51 |
| ANCHORAGE_WAITING | Special craft | vessel_type | 95 | 8.98 | 20.96 |

## Main Caveats

- AIS vessel type, destination, and ETA are self-reported and can be stale or blank.
- Stage 2 berth and waiting events are reconstructed heuristics, not official Hamburg Port operational records.
- Low-speed flags can include normal harbor maneuvering, service operations, or sparse-ping artifacts.
- Because the collection is still not a continuous multi-week dataset, the baselines are useful for a portfolio demonstration but should not be treated as production thresholds.

## Why This Is Presentable

A small set of honest, explainable flags is stronger than a polished black-box anomaly score. A technical reviewer can see the rule, the threshold, the observed value, and the caveat in the same row.

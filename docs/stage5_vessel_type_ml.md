# Stage 5: Supervised Vessel-Type Classification from Behavior

This is the first genuinely supervised ML stage in the project. The label is the self-reported AIS vessel type from `ShipStaticData`; the features are movement and event behavior reconstructed from AIS pings.

## Why This Is Supervised

Stage 4 anomaly detection did not have a ground-truth label saying `this event is anomalous`, so we had to define expected behavior with rules and statistics. Stage 5 is different: each vessel can report an AIS type such as Cargo, Tanker, Passenger, or Tug. That self-reported type is imperfect, but it is a real existing label. We are not inventing ground truth; we are testing whether behavior alone can predict the reported type.

The interview version: anomaly detection asks `does this behavior violate an expected pattern?`; supervised classification asks `given labeled examples, can behavior predict the label on vessels the model has not seen before?`

## Feature Design

| Feature family | Examples | Why it can help |
| --- | --- | --- |
| Speed profile | mean/max/p90 speed, stationary share, fast share | Passenger and service craft often have different speed rhythms than cargo/tanker port calls. |
| Course/heading stability | average and p90 course/heading changes | Tug/service vessels may maneuver more; cargo/tanker tracks can be steadier during approach. |
| Spatial coverage | lat/lon range, path distance, berth-proxy share | Local harbor traffic and deep-sea calls occupy the capture box differently. |
| Reconstructed dwell behavior | waiting count, berth count, total/mean/max dwell | Cargo/tanker/other ship calls can show different waiting and berth-like dwell patterns. |
| Draught comparison only | has/mean/max draught | Draught is physically meaningful but strongly correlated with vessel type, so it is reported separately from the movement-only model. |

We do not include MMSI, vessel name, AIS type code, destination, ETA, or dimensions as model features. Those would either directly identify the vessel/type or make the problem less about behavior.

## Split Strategy

The split is per vessel, not per ping or per event. A per-ping split would leak the same vessel into both train and test, letting the model memorize that vessel's repeated behavior. One row per vessel keeps the evaluation closer to the real question: can behavior generalize to vessels not seen during training?

## Data Used

- Vessels with usable labels and enough pings before class filtering: 899
- Vessels used for model training/evaluation after class filtering: 799
- Dropped during feature build: {'unknown_label': 26, 'too_few_pings': 56, 'no_position_pings': 7}

### Label Distribution Used

| reported_vessel_type | vessel_count |
| --- | --- |
| Cargo | 306 |
| Dredging / underwater ops | 31 |
| Other ship | 131 |
| Passenger | 144 |
| Tanker | 114 |
| Tug | 73 |

### Classes Excluded From Modeling

| reported_vessel_type | vessel_count | reason |
| --- | --- | --- |
| Diving ops | 1 | fewer than min_class_count=25 |
| Fishing | 5 | fewer than min_class_count=25 |
| High-speed craft | 3 | fewer than min_class_count=25 |
| Pilot vessel | 9 | fewer than min_class_count=25 |
| Pleasure craft | 11 | fewer than min_class_count=25 |
| Port tender | 9 | fewer than min_class_count=25 |
| Sailing | 7 | fewer than min_class_count=25 |
| Special craft | 23 | fewer than min_class_count=25 |
| Towing | 3 | fewer than min_class_count=25 |
| Type 1 | 1 | fewer than min_class_count=25 |
| Type 10 | 1 | fewer than min_class_count=25 |
| Type 101 | 1 | fewer than min_class_count=25 |
| Type 38 | 2 | fewer than min_class_count=25 |
| Type 39 | 1 | fewer than min_class_count=25 |
| Wing in ground | 23 | fewer than min_class_count=25 |

## Model Results

The primary model is a shallow decision tree using movement-only features. A random forest is included only as a comparison point, and a movement-plus-draught decision tree is reported to show the draught tradeoff.

| model_name | feature_set | accuracy | balanced_accuracy |
| --- | --- | --- | --- |
| decision_tree_movement_only | movement_only | 0.35 | 0.3432 |
| random_forest_movement_only | movement_only | 0.475 | 0.3876 |
| decision_tree_movement_plus_draught | movement_plus_draught | 0.425 | 0.4509 |

### Per-Class Metrics: Movement-Only Decision Tree

Per-class metrics matter because the data is imbalanced. Overall accuracy can look acceptable while the model performs poorly on smaller classes.

| reported_vessel_type | precision | recall | f1_score | support |
| --- | --- | --- | --- | --- |
| Cargo | 0.6667 | 0.3377 | 0.4483 | 77 |
| Dredging / underwater ops | 0.0652 | 0.375 | 0.1111 | 8 |
| Other ship | 0.3333 | 0.0606 | 0.1026 | 33 |
| Passenger | 0.4286 | 0.5833 | 0.4941 | 36 |
| Tanker | 0.2727 | 0.5357 | 0.3614 | 28 |
| Tug | 0.6 | 0.1667 | 0.2609 | 18 |

![Movement-only confusion matrix](../data/processed/stage5/confusion_matrix_movement_tree.png)

![Movement-only feature importances](../data/processed/stage5/feature_importance_movement_tree.png)

## Disagreements

Disagreements below use `random_forest_movement_only`, the better-performing movement-only model in this run. A disagreement is where the behavior-based prediction differs from the vessel's self-reported AIS type. These are not claims that the AIS type is wrong. They are prompts for interpretation: unusual behavior, weak features, short collection windows, or noisy/self-reported labels can all produce disagreement.

| vessel_key | reported_vessel_type | predicted_vessel_type | prediction_confidence | ping_count | stationary_ping_share | max_sog | hypothesis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TEST_VESSEL_0121 | Other ship | Passenger | 0.857 | 1177 | 0.6236 | 8.8 | Mostly stationary behavior in this collection window may make reported Other ship look like Passenger; this is likely a window/feature limitation unless repeated. |
| TEST_VESSEL_0068 | Tanker | Cargo | 0.6202 | 51 | 1.0 | 0.1 | Mostly stationary behavior in this collection window may make reported Tanker look like Cargo; this is likely a window/feature limitation unless repeated. |
| TEST_VESSEL_0143 | Other ship | Cargo | 0.5867 | 135 | 1.0 | 0.0 | Mostly stationary behavior in this collection window may make reported Other ship look like Cargo; this is likely a window/feature limitation unless repeated. |
| TEST_VESSEL_0113 | Tanker | Cargo | 0.5791 | 72 | 1.0 | 0.1 | Mostly stationary behavior in this collection window may make reported Tanker look like Cargo; this is likely a window/feature limitation unless repeated. |
| TEST_VESSEL_0072 | Tanker | Cargo | 0.5745 | 26 | 0.0 | 10.2 | Cargo/tanker/other-ship classes can overlap in port approach behavior; draught and longer route context may be needed to separate them. |
| TEST_VESSEL_0037 | Other ship | Cargo | 0.5739 | 33 | 1.0 | 0.1 | Mostly stationary behavior in this collection window may make reported Other ship look like Cargo; this is likely a window/feature limitation unless repeated. |
| TEST_VESSEL_0195 | Cargo | Tug | 0.5736 | 730 | 0.963 | 9.5 | Mostly stationary behavior in this collection window may make reported Cargo look like Tug; this is likely a window/feature limitation unless repeated. |
| TEST_VESSEL_0154 | Cargo | Tanker | 0.5642 | 21 | 0.4762 | 10.2 | Cargo/tanker/other-ship classes can overlap in port approach behavior; draught and longer route context may be needed to separate them. |
| TEST_VESSEL_0073 | Tanker | Cargo | 0.5614 | 25 | 0.4 | 13.8 | High-speed movement made the vessel behavior resemble Cargo. This may be real operational behavior rather than a bad AIS type label. |
| TEST_VESSEL_0033 | Cargo | Tanker | 0.547 | 149 | 0.1544 | 14.0 | High-speed movement made the vessel behavior resemble Tanker. This may be real operational behavior rather than a bad AIS type label. |
| TEST_VESSEL_0155 | Passenger | Cargo | 0.5168 | 59 | 1.0 | 0.0 | Mostly stationary behavior in this collection window may make reported Passenger look like Cargo; this is likely a window/feature limitation unless repeated. |
| TEST_VESSEL_0080 | Tanker | Cargo | 0.5107 | 16 | 1.0 | 0.0 | Mostly stationary behavior in this collection window may make reported Tanker look like Cargo; this is likely a window/feature limitation unless repeated. |

## Interpretable Tree Rules

The movement-only decision tree is intentionally shallow so the first model can be explained in an interview.

```text
|--- active_days <= 4.50
|   |--- mean_wait_minutes <= 14.03
|   |   |--- observation_hours <= 49.01
|   |   |   |--- lat_range <= 0.00
|   |   |   |   |--- stationary_event_count <= 0.50
|   |   |   |   |   |--- class: Cargo
|   |   |   |   |--- stationary_event_count >  0.50
|   |   |   |   |   |--- class: Dredging / underwater ops
|   |   |   |--- lat_range >  0.00
|   |   |   |   |--- ping_count <= 162.00
|   |   |   |   |   |--- class: Tanker
|   |   |   |   |--- ping_count >  162.00
|   |   |   |   |   |--- class: Cargo
|   |   |--- observation_hours >  49.01
|   |   |   |--- path_distance_km <= 58.28
|   |   |   |   |--- mean_abs_heading_change <= 6.86
|   |   |   |   |   |--- class: Cargo
|   |   |   |   |--- mean_abs_heading_change >  6.86
|   |   |   |   |   |--- class: Other ship
|   |   |   |--- path_distance_km >  58.28
|   |   |   |   |--- observation_hours <= 99.75
|   |   |   |   |   |--- class: Cargo
|   |   |   |   |--- observation_hours >  99.75
|   |   |   |   |   |--- class: Tanker
|   |--- mean_wait_minutes >  14.03
|   |   |--- departure_count <= 0.50
|   |   |   |--- class: Dredging / underwater ops
|   |   |--- departure_count >  0.50
|   |   |   |--- class: Tug
|--- active_days >  4.50
|   |--- path_distance_km <= 90.69
|   |   |--- waiting_event_count <= 37.00
|   |   |   |--- total_wait_minutes <= 36.06
|   |   |   |   |--- path_distance_km <= 15.38
|   |   |   |   |   |--- class: Dredging / underwater ops
|   |   |   |   |--- path_distance_km >  15.38
|   |   |   |   |   |--- class: Passenger
|   |   |   |--- total_wait_minutes >  36.06
|   |   |   |   |--- std_sog <= 3.39
|   |   |   |   |   |--- class: Dredging / underwater ops
|   |   |   |   |--- std_sog >  3.39
|   |   |   |   |   |--- class: Tanker
|   |   |--- waiting_event_count >  37.00
|   |   |   |--- p90_abs_cog_change <= 8.10
|   |   |   |   |--- class: Dredging / underwater ops
|   |   |   |--- p90_abs_cog_change >  8.10
|   |   |   |   |--- stationary_event_count <= 54.00
|   |   |   |   |   |--- class: Tug
|   |   |   |   |--- stationary_event_count >  54.00
|   |   |   |   |   |--- class: Tug
|   |--- path_distance_km >  90.69
|   |   |--- lat_range <= 0.04
|   |   |   |--- moored_status_share <= 0.10
|   |   |   |   |--- class: Passenger
|   |   |   |--- moored_status_share >  0.10
|   |   |   |   |--- class: Passenger
|   |   |--- lat_range >  0.04
|   |   |   |--- total_berth_minutes <= 240.65
|   |   |   |   |--- observation_hours <= 320.81
|   |   |   |   |   |--- class: Cargo
|   |   |   |   |--- observation_hours >  320.81
|   |   |   |   |   |--- class: Other ship
|   |   |   |--- total_berth_minutes >  240.65
|   |   |   |   |--- class: Passenger

```

## Narrative Connection

Your thesis found invoice data anomalies with deterministic rules. Stage 4 echoed that approach on vessel movement. Stage 5 adds a different kind of disagreement: a model learns from real labels, then highlights cases where behavior suggests a different vessel type than the AIS report. The important distinction is that the model is supervised because the label already exists.

## Caveats

- AIS vessel type is self-reported, so it is a practical label, not a perfect registry truth.
- Rare vessel categories were excluded from model evaluation because there were too few examples to split honestly.
- Features are built from our observed collection windows, so a vessel caught mostly stationary can look unlike its normal operating profile.
- Draught improves physical separability but can make the task less purely behavioral, so the report separates movement-only and movement-plus-draught results.

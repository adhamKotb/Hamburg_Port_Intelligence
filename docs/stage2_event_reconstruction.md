# Stage 2: Event Reconstruction Rules

Raw AIS pings are observations, not port events. A vessel transmits position,
speed, course, heading, and sometimes navigational status. It does not transmit
"I arrived", "I waited at anchorage", "I occupied berth X", or "I departed".
Those events are inferred by segmenting a vessel track over time.

## Simplified Heuristics

These rules are intentionally simple and transparent. They are not official
Hamburg Port operational rules because this project does not have berth
allocation data, tug orders, pilotage records, terminal schedules, or official
berth polygons.

### ARRIVAL_INFERRED

Rule: the first position ping for a vessel occurs more than 5 minutes after the
capture starts.

Why: AISstream only sends positions inside our subscribed boxes, so the first
observed ping is the first moment we saw the vessel inside our capture area.

Tradeoff: if a vessel was inside the box but silent before its first ping, this
will look like an arrival even though it is only sparse reporting.

### ANCHORAGE_WAITING

Rule: speed over ground is at or below 0.5 knots for at least 5 minutes outside
the rough berth proxy area.

Why: waiting usually means the vessel is nearly stationary for multiple pings,
not just briefly slow.

Tradeoff: 5 minutes is short because our Stage 1 capture is only 30 minutes; a
production rule would usually require a longer dwell period.

### BERTH

Rule: speed over ground is at or below 0.5 knots for at least 10 minutes inside
the rough Hamburg berth proxy rectangle:

```text
lat 53.49 to 53.57
lon 9.84 to 10.08
```

Why: berth occupancy should look like sustained near-zero movement in the inner
port area.

Tradeoff: this rectangle is a proxy and includes waterway and non-berth spaces;
real berth detection should use terminal and berth polygons.

### DEPARTURE_INFERRED

Rule: the last position ping for a vessel occurs more than 5 minutes before the
capture ends, and the vessel was near a capture boundary or moving faster than
1 knot.

Why: if the track disappears before the capture ends near a boundary or while
moving, leaving the subscribed area is plausible.

Tradeoff: absence of AIS pings can also mean sparse reporting, receiver gaps, or
transponder silence, so this is not a confirmed departure.

## Known Failure Modes

- A vessel slowing in a traffic lane can be mistaken for waiting if we only look
  at speed.
- A vessel already inside the box when collection starts cannot produce a true
  observed arrival.
- A vessel still inside the box when collection ends cannot produce a true
  observed departure.
- A short 30-minute capture is too short for confident full port-call cycles.

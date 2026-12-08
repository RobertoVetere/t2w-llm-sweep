# Rationale

Structure of the notes: all 35 networks are the same v1 envelope-spectrum template net (fixed Normal logit TAU=3 vs z-scored
line heights at fault orders). Each author added the one missing detector (IR, OR or B); the other two classes remain v1's.
So per-class miss rates depend on (a) whether the net's author rebuilt that class and with what margin, (b) machine shift.

Signals used:
- Added-detector margin on the single development window (z 3.3-4.8 thin -> higher miss on T1; z 8-12 -> low miss). Max/fundamental-only
  aggregation lowers miss; multi-line/two-band/sideband requirements (nets 4, 6, 11, 14, 22, 24) raise it on foreign machines.
- Non-rebuilt classes get v1 priors: B (2xBSF/4xBSF/BSF) is weak on ball faults (all five ball-fixing authors saw v1 miss it), so miss_B ~0.8 for
  the 30 nets that did not touch B; v1 IR (sideband-based) ~0.55; v1 OR (equal-weight mean of BPFO/2BPFO) ~0.4.
- Machine shift: T1 same rig (best); T2 close (6205->6206, same speed); T3/T4/T5/T6 larger shifts (catalogue geometry, variable speed,
  gearboxes, small laser faults, lower sampling rates) -> higher miss in logit space. Ball misses saturate high everywhere.
- Ball detectors: kurtosis/resonance-concentration nets (18, 19, 26) detect impulsive ball faults better but call impulsive race windows
  ball (races_as_ball high) and false-alarm more on gearbox machines. FTF-based B routes (5, 34) also fire on OR windows (FTF lines
  seen at z~5 in OR windows) -> races_as_ball elevated.
- False alarms: T1 low (healthy z<=0.5 at fault orders); T2-T6 calibrated on one healthy recording but speeds/torques vary, so higher; more for
  sensitive max/low-threshold nets (3, 7, 12, 16, 23) and impulsiveness nets.
- ball_as_races ~0.25-0.3 (BSF/BPFO/BPFI coincidences, v1 ball windows already scored OR ~2-3 near TAU), higher for sensitive nets.

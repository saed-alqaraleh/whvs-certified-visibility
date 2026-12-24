# Pose-estimator characterization and 20 ms replay

Status: software ready and tested with synthetic inputs. No camera data, independent reference or estimator logs were available for this run. No measured tolerance or robot-trial decision is claimed.

## Collect synchronized measurements

1. Use the intended camera, estimator settings, and a separately calibrated independent reference. Record the relative transform between the reference and camera/target frames and the reference's accuracy, timing uncertainty, and calibration method. Use a common clock or determine and record its offset and drift independently. Do not align tracks by minimizing the observed errors.
2. Record several open-loop passes near each route, including slow passages and motion matching the intended experiment near an image border. Record at least a short pre-roll and the entire 4.04 s Case 1a or 4.02 s planar preterminal phase plus the chosen terminal observation duration (2 s with the default replay), with reference coverage at capture and consumer times. A recording is best matched to the replay when its reference trajectory is close to the same route. Record target geometry, estimator and camera settings, sequence IDs, missed detections, and timestamps even when a pose fails.
3. Express both poses in the same goal camera frame and principal rotation-vector chart as the model. The translation is the camera center in metres. The rotation vector maps current camera coordinates into goal-camera coordinates. Do not substitute Euler angles. Export one pair of CSV files per trial, with timestamps in seconds in the same clock domain.

Reference CSV:

    time_s,cx_m,cy_m,cz_m,rx_rad,ry_rad,rz_rad

Estimator CSV:

    capture_s,arrival_s,valid,cx_m,cy_m,cz_m,rx_rad,ry_rad,rz_rad

Capture time is the image timestamp and arrival time is when the estimate becomes available to the controller. The reference rows must be strictly time ordered. The estimator rows must be ordered by arrival. Mark an explicit failed estimate valid=0 and leave its pose fields empty. Missing packets are handled through the estimate age threshold. Retain separate sequence and camera logs if the goal is to attribute losses to capture, estimation, or transport. The code reports invalid, missing and stale control ticks, rather than attempting to infer missing frames from timing alone.

## Run and interpret

    python replay.py case1 --reference reference.csv --estimator estimator.csv --start-s 10.0 --max-age-s 0.04 --max-reference-gap-s 0.02 --out case1_run01

Use planar instead of case1 for the second target. The numbers in this command illustrate the file interface. Choose the start timestamp, packet-age cutoff and maximum reference gap based on the real control and measurement protocol. The measurement timestamps must cover all requested ticks without a gap exceeding the chosen reference threshold where interpolation is needed.

At each 20 ms tick the replay uses the newest capture available by that tick, including explicit invalid notifications. It linearly interpolates the already aligned reference in the pose chart over validated short gaps. The report separates capture-time tracking residuals from effective residuals at the controller tick. Effective residuals include the discrepancy due to stale measurements during motion. It also reports delivery latency, estimate age, tail statistics, and the longest invalid-tick streak. Reference margin 0.02 is used as a reporting stratum for near-edge ticks, independent of any acceptable minimum replay margin.

The recorded effective error is added in order to the simulated true pose, starting at the selected route center, and is used to compute the held velocity. The true synthetic trajectory is monitored at ten substeps per hold, including endpoints. The script uses midpoint weights by default and runs the same radial and terminal policies as the two archived routes. At a missing, invalid or stale packet it stops the simulated trial and records the reason, because no dropout controller has been verified. Characterization continues across the recording. A visibility loss, nonpositive depth, or pose-chart exit is also recorded as an interruption. Capture residual statistics are weighted by valid control ticks and can include a reused packet. Delivery latency statistics use the valid packets arriving within the analysis window.

The outputs are summary.json and ticks.json. They include minimum sampled normalized visibility margin, terminal-switch pose norm, final translation and rotation-chart errors on completed trials, and the timestamp-aligned residual series. Replay is a sampled simulation with externally supplied disturbances. Estimator errors can depend on the camera trajectory, so check reference-route alignment and repeat near-edge passes before using replay to guide a hardware experiment. Empirical quantiles and replay outcomes are not deterministic bounds.

Before examining trial outcomes, set the required minimum visibility margin, terminal translation and rotation tolerances, and allowable interruption rate for the intended experiment. If either route fails those criteria, inspect timing/visibility and revise the controller or route before choosing a certificate target. If replay meets the criteria, use observed residuals, uncertainty and latency to propose a disturbance model for tighter verification. That model still needs a justified deterministic bound for a worst-case claim.

Run python smoke_test.py to reproduce the synthetic checks. These exercise CSV ingestion, completed replay, dropout termination, and the separation of latency-induced effective error from capture error.

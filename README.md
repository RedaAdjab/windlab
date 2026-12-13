# WindLab

**A reproducible data-quality and AI-analysis toolkit for LoRaWAN wind telemetry.**

WindLab is the data-science continuation of my low-power wind-monitoring project
at CDER. It takes decoded uplinks from an ATMOS 22 ultrasonic anemometer and
turns them into a quality-checked time series for wind analysis, forecasting,
and adaptive reporting.

![Adaptive reporting trade-off from synthetic demo data](docs/images/reporting-pareto.png)

*Example comparison of reporting policies. The dashed line marks the 30-second
per day airtime budget used in the simulation. Energy values are estimates, not
measured battery savings.*

## Project context

The original system connects an **ATMOS 22** wind sensor over SDI-12 to an
**STM32L073RZ** node, with a Tekbox bridge and SX1272 LoRa radio. A gateway and
The Things Network (TTN) deliver uplinks through MQTT to a Python bridge,
InfluxDB, and Grafana. The node sends an eight-byte fixed-point payload
containing wind speed, direction, gust, and temperature; the validation cadence
was 20 seconds.

WindLab builds on that telemetry and the report's low-power focus. It is the
**analysis layer**, not a replacement for the embedded firmware, TTN bridge,
database, or dashboard.

## What it does

- **Quality control:** retain source values while flagging failed reads,
  ambiguous calm readings, physical-range violations, spikes, and stuck values.
  Use frame counters to identify gaps, duplicates, and likely node restarts.
- **Wind exploration:** summarize diurnal patterns, wind direction, Weibull
  speed distribution, 10-minute turbulence, and autocorrelation. Direction is
  treated as circular data using vector components.
- **Imputation and anomaly baselines:** compare methods on deliberately masked
  gaps and evaluate anomaly detectors against injected synthetic faults.
- **Forecast benchmark:** compare persistence and ridge-regression baselines
  using chronological walk-forward evaluation for 10-, 30-, and 60-minute
  horizons.
- **Adaptive reporting study:** replay reporting policies and compare frame
  counts, estimated airtime, reconstruction error, and modeled radio energy.

The aim is an honest, reproducible benchmark—not a claim that one model or
reporting policy will generalize to every site.

The full analysis writes quality tables, exploration summaries, benchmark
metrics, and plots under `results\`. `plots` enables figures, `ml` enables
optional scikit-learn comparisons, and `dev` installs the test runner.

## Input and output

The CLI accepts decoded TTN JSON, JSONL/NDJSON, or flat CSV data. TTN uplinks
should include the reception timestamp, frame counter, the four decoded sensor
fields, and—when available—gateway ID, RSSI, SNR, and data rate. Timestamps must
include a timezone; WindLab does not guess the timezone for local times.

The analysis produces a counter-aligned master grid, QC summary, exploratory
tables, imputation and anomaly comparisons, forecast predictions and metrics,
and adaptive-reporting results. Run `python -m windlab --help` to see the
individual pipeline commands.

## Technical notes and limits

- Missing-frame detection uses frame counters rather than reception-time gaps.
  Counter resets are inferred with a documented heuristic; explicit OTAA/rejoin
  events are needed to identify every restart exactly.
- Forecasting uses past-only features and chronological splits. Direction is
  forecast as wind `u` and `v` components rather than as a linear angle.
- Reporting energy is estimated from the report's modeled node-cycle and radio
  charges. It is not a measurement of battery life or actual NUCLEO current.
- TTN reception time is not sensor measurement time. The sensor temperature
  can be affected by solar heating, and one site's short campaign cannot
  establish general wind-resource characteristics.

# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `py.typed` marker so downstream type-checkers consume the bundled type hints (PEP 561).
- `LICENSE` (MIT) and this changelog.
- `RayFilter` is now exported from `pysimbay.filter`.
- Optional dependency extras: `distributed` (Ray) and `plotting` (matplotlib/pandas).
- `cluster.env.example` with placeholder values; real `cluster.env` is git-ignored.

### Changed
- Weight updates are computed in log space with a log-sum-exp normalization to
  avoid spurious uniform resets from likelihood underflow.
- Observability (metrics server + OTLP tracing) is opt-in via the
  `PYSIMBAY_OBSERVABILITY` environment variable; it is no longer started
  automatically inside Ray actors or the local run path.
- `@trace_methods` only instruments classes when observability is enabled.
- Prometheus and OTLP endpoints no longer default to internal cluster
  addresses; set `PYSIMBAY_PROMETHEUS_URL` / `PYSIMBAY_OTLP_ENDPOINT` to opt in.
- The distributed (Ray) controller now seeds its RNG from the run seed for
  reproducible resampling.

### Fixed
- Removed a `time.sleep(1.0)` debug artifact from the main run loop.
- Implemented `WarpSimulation.reorder_state` (it was a silent no-op), so ancestry
  reordering after resampling now works on the GPU backend.
- `run()` deep-copies per-step state to avoid mutating the caller's input.

### Removed
- Dead Ray-tracing disable path and unused env-var constants in `tracing.py`.

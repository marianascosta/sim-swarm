# Changelog

## 0.1.0 — 2026-06-19

- Initial release.
- Particle-filter inference runtime with MuJoCo and MuJoCoWarp backends.
- Local and distributed (Ray) execution modes.
- Remote GPU cluster support via `ray_address` + `execution="distributed"`.
- Kubernetes cluster deployment configs in `cluster/`.

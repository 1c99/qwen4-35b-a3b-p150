# Changelog

All notable changes to qwen4-35b-a3b-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-17

### Added

- `packaging/ci/suite.yaml`: the device suite, the device-test failures the card lists, and the card speed rows, for
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the WAVEFIVE
  evidence, the baseline for the 15% regression check.

### Changed

- Development tooling, not used by the package at run time: the accuracy check v2 reference and gate runner
  (`code/scripts/cleanroom_v2.py`), with tt-med-common 0.2.0 vendored. Its results are not in this release.

## [0.1.0] - 2026-12-15

### Added

- First public release of Qwen4-35B-A3B on Tenstorrent p150a.
- TTNN port of the Qwen4-35B-A3B text decoder (`Qwen/Qwen4-35B-A3B`) for one Tenstorrent p150a, pinned to tt-metal v0.81.0-rc1 (`18b718f8`), with the `fast` and `accurate` profiles and a 2048-token context.
- Python API (`tt_qwen4.api.Qwen4`) and an OpenAI-compatible server with `POST /v1/chat/completions` and `POST /v1/completions`.
- Device speed evidence from one p150a in the WAVEFIVE test PC, measured on 2026-12-11, in `packaging/evidence/p150/wavefive-r7-9700x/`.
- README in the public layout, `docs/VALIDATION.md` (accuracy validation in progress; results in v0.2), `docs/PERFORMANCE.md`, `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `SECURITY.md` and a CI workflow for ruff and the host tests.

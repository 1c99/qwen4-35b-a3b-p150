# Changelog

All notable changes to qwen4-35b-a3b-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.4] - 2026-12-31

### Added

- `packaging/evidence/p150/wavefive-r7-9700x/`: `trace.json`, `bench_base.jsonl`, `ops.json` and `coldcache.json`, the
  files of release v0.1.0, unchanged. 0.1.1 stopped shipping them while the docs still cited their numbers.
- The accuracy check v2 record of 2026-12-17, `cleanroom-v2/results.json` in the same folder (sha256
  `97656df23b34b1a1eac8c672a0eaaac12e460a028a5d246bf1192f48faeee721`, the one README and `docs/VALIDATION.md` name).
  No new run; the verdict stays FAIL (8 of 12 rows pass).

### Fixed

- README and `docs/VALIDATION.md` said that record was not part of the release; it now is.
- `docs/PERFORMANCE.md` said its text is copied unchanged from the model card. It is not.
- `SERVING.md`, `PYTHON.md` and `code/PYTHON.md` said the smoke test has a reference check. It reads no reference file.
- `SECURITY.md` and `CONTRIBUTING.md` named a `cpu_fp32` backend that this port does not have.
- `NOTICE` and the model card said the samples ship with fp32 reference results. They do not.
- The model card linked four Hugging Face pages that are not public (MedSAM, MedGemma 4B, FleXray, H-optimus-0); the
  links now point to GitHub.

### Changed

- `tt_qwen4.__version__` now exists and equals the release tag.
- Files changed under `code/` since 0.1.3: `PYTHON.md`, `tt_qwen4/__init__.py`, `tt_qwen4/samples/README.md` and
  `tt_qwen4/tests/test_gates.py` (the last one by the wording change listed below).
- docs: the 12 rows of the accuracy check v2 run of 2026-12-17 are published in the README and `docs/VALIDATION.md`, FAIL rows first. The verdict stays FAIL (8 of 12 rows pass). No new run.
- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section 4(d)).
- Docs only, after an install test that followed these pages: `hf` comes with the Quickstart install; `PYTHON.md` describes the tensor-cache folder name correctly; the host command in `SERVING.md` listens on 127.0.0.1, because the server has no authentication.
- Docs only: the README, `PYTHON.md` and `SERVING.md` say the port needs tt-metal `18b718f8` and how to set it up; `SERVING.md` gives the default profile as `fast`, which it is; the release banner no longer names v0.1.1. No code line, number or result changed. `code/PYTHON.md` changed too, so `code_sha256` in `build_info.json` changed.
- Docs wording only: the machine the numbers were measured on is now called "the test PC". No code, number or link changed.

## [0.1.3] - 2026-12-25

### Changed

- README, model card and `docs/VALIDATION.md` said that the accuracy validation was in progress. It had finished:
  accuracy check v2 of 2026-12-17 (the test PC's p150a) is FAIL, 8 of 12 rows pass. They now say so. The per-row results
  are not published yet, and the skip message of the host tests no longer promises them in v0.2. No new measurement
  and no change to the model or runtime code.

## [0.1.2] - 2026-12-17

### Removed

- Not listed in the 0.1.1 entry: 0.1.1 stopped shipping the development evidence of 0.1.0 under `packaging/evidence/`
  (device test logs, per-stage and end-to-end PCC records, gate checks, served smoke tests, earlier runs). The release
  ships the speed files its docs read.

### Fixed

- `packaging/evidence/config.json` and `packaging/evidence/tensors.json`, which NOTICE describes, now ship (the
  upstream configuration and the tensor list, no weight values).
- NOTICE names the vendored tt-med-common (`code/tt_qwen4/_vendor/tt_med_common`).
- README and model card: they said `docs/PERFORMANCE.md` gives every speed row with its N, p90 and evidence file,
  which not every page does; they now say it gives every speed row and how it was measured.

## [0.1.1] - 2026-12-17

### Added

- `packaging/ci/suite.yaml`: the device suite, the device-test failures the card lists, and the card speed rows, for
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the test PC
  evidence, the baseline for the 15% regression check.

### Changed

- Development tooling, not used by the package at run time: the accuracy check v2 reference and gate runner
  (`code/scripts/cleanroom_v2.py`), with tt-med-common 0.2.0 vendored. Its results are not in this release.

## [0.1.0] - 2026-12-15

### Added

- First public release of Qwen4-35B-A3B on Tenstorrent p150a.
- TTNN port of the Qwen4-35B-A3B text decoder (`Qwen/Qwen4-35B-A3B`) for one Tenstorrent p150a, pinned to tt-metal v0.81.0-rc1 (`18b718f8`), with the `fast` and `accurate` profiles and a 2048-token context.
- Python API (`tt_qwen4.api.Qwen4`) and an OpenAI-compatible server with `POST /v1/chat/completions` and `POST /v1/completions`.
- Device speed evidence from one p150a in the test PC, measured on 2026-12-11, in `packaging/evidence/p150/wavefive-r7-9700x/`.
- README in the public layout, `docs/VALIDATION.md` (accuracy validation in progress; results in v0.2), `docs/PERFORMANCE.md`, `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `SECURITY.md` and a CI workflow for ruff and the host tests.

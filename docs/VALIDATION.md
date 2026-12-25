# Qwen4-35B-A3B on Tenstorrent p150a: validation

**v2 accuracy check: FAIL (8 of 12 rows pass), results not published yet.** The check ran on 2026-12-17 on the test PC's p150a, on the model code that this release ships. It compares the p150a with the same model in fp32 on a CPU, with [pass criteria fixed before the measurement](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md). It measures agreement with fp32, not task accuracy.

Release v0.1 ships the code, the fp32 CPU reference backend, the HTTP server and the speed measurements of the WAVEFIVE test PC.
The accuracy gates, the reference outputs they are checked against and the per-row results are not part of this release.
Host tests that need those files are reported as skipped, with the missing path in the reason.

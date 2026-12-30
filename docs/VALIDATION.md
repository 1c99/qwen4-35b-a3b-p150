# Qwen4-35B-A3B on Tenstorrent p150a: validation

**v2 accuracy check: FAIL (8 of 12 rows pass).** The check ran on 2026-12-17 on the test PC's p150a, on the model code that this release ships. It compares the p150a with the same model in fp32 on a CPU, with [pass criteria fixed before the measurement](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md). It measures agreement with fp32, not task accuracy.

Rows per profile: `accurate` 4 PASS, 2 FAIL; `fast` 4 PASS, 2 FAIL. Every row of that run is below, FAIL rows first.

`device vs fp32` and `bf16 CPU vs fp32` are the metric of each output against the fp32 output. `d_device` and `e_ref` are the same two values as distances from a perfect match, and `bound` is 1.5 x `e_ref` plus the floor of the metric's type. A row passes when `d_device` is at most `bound`. `gate` and `heldout` are two fixed sets of cases; both are judged by the same rule.

| profile | split | metric | device vs fp32 | bf16 CPU vs fp32 | d_device | e_ref | bound | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `accurate` | gate | `next_token_top1` | 0.75 | 0.875 | 0.25 | 0.125 | 0.1885 | **FAIL** |
| `accurate` | gate | `tf_agreement` | 0.91796875 | 0.9609375 | 0.08203125 | 0.0390625 | 0.05959375 | **FAIL** |
| `fast` | gate | `tf_agreement` | 0.92578125 | 0.9609375 | 0.07421875 | 0.0390625 | 0.05959375 | **FAIL** |
| `fast` | heldout | `next_token_top1` | 0.75 | 0.875 | 0.25 | 0.125 | 0.1885 | **FAIL** |
| `accurate` | gate | `next_token_in_top5` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `accurate` | heldout | `next_token_top1` | 0.875 | 0.875 | 0.125 | 0.125 | 0.1885 | PASS |
| `accurate` | heldout | `next_token_in_top5` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `accurate` | heldout | `tf_agreement` | 0.9521739130434783 | 0.9608695652173913 | 0.047826086956521685 | 0.03913043478260869 | 0.05969565217391304 | PASS |
| `fast` | gate | `next_token_top1` | 0.875 | 0.875 | 0.125 | 0.125 | 0.1885 | PASS |
| `fast` | gate | `next_token_in_top5` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `fast` | heldout | `next_token_in_top5` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `fast` | heldout | `tf_agreement` | 0.9521739130434783 | 0.9608695652173913 | 0.047826086956521685 | 0.03913043478260869 | 0.05969565217391304 | PASS |

The rows are copied as they are from the run's results file (sha256 `97656df23b34b1a1eac8c672a0eaaac12e460a028a5d246bf1192f48faeee721`, code at `fd2316d`, scored 2026-12-17). That file is [`results.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json) in this release; the commit it names is from the development history, which is not public.

Release v0.1 ships the code, the fp32 CPU reference backend, the HTTP server and the speed measurements of the test PC.
The accuracy gates and the reference outputs they are checked against are not part of this release.
Host tests that need those files are reported as skipped, with the missing path in the reason.

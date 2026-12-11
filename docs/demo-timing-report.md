# MortgageLens AI demo timing report

December 11, 2026

The three-session live benchmark completed 6 of 6 expected synthetic workflow paths. The single-session pilot finalized its decision memo in 3.4 seconds. Cold-index timing came from isolated runs of the deployed application build. [Live MortgageLens demo](https://huggingface.co/spaces/shivMi/mortgage-lens-ai)

## Measurement method

Each live batch submitted three bundled cases through independent Gradio sessions on the running Hugging Face Space. The pilot primed the policy index. One underwriting worker served all stages. API timings run from queue submission to the terminal result and exclude rendering and reviewer wait. [Deployed queue setup](https://huggingface.co/spaces/shivMi/mortgage-lens-ai/blob/1ba7b5d79348e016f829dbc12b9d0d95e7f98993/app.py#L294)

## Observed stage latency

| **Stage** | **n** | **p50 (s)** | **p95 (s)** | **Max queue (s)** | **Target (s)** |
| --- | --- | --- | --- | --- | --- |
| Warm live · first result | 6 | 110.9 | 172.8 | 128.8 | 120 |
| Warm live · evidence to review | 3 | 96.2 | 102.4 | 80.5 | 75 |
| Warm live · sign-off to memo | 5 | 39.9 | 70.7 | 67.1 | 30 |
| Cold local · first result | 4 | 47.7 | 53.1 | 0.0 | 150 |
| Warm local · queued first result | 2 | 167.0 | 184.5 | 149.6 | 120 |

n counts completed stage results. Nearest-rank p95 equals the sample maximum here. These small samples describe the tested conditions. The targets are proposed HLD limits. Live cold timing and production p95 need further measurement.

## Errors and completion

5 live sessions produced a final memo. 1 stopped at the expected evidence request. The live batch recorded zero failed sessions and zero timeouts. The local benchmark recorded 1 timeout.

The live target was exceeded for 3/6 first results, 2/3 evidence reviews and 3/5 final memos. Queue wait ends when the Gradio handler starts.

## Recommendations

In the slowest live sign-off, 67.1 s of the 70.7 s total elapsed in the queue. Propose two bounded queues on the application server. One worker handles analysis and evidence. Another handles sign-off and memo generation. Different cases can progress concurrently. Keep actions ordered per case and allow sign-off only after underwriter review.

Repeat the three-user benchmark on deployment-matched staging and check the 30 s sign-off-to-memo p95 target. Show queue progress and record queue wait, processing time, model time, retries and memo fallback. Prebuild the versioned policy index.

## Concurrent case timings

Each timing cell shows seconds to complete, followed by seconds queued in parentheses. A dash marks an unreached or inapplicable stage. Cases and reviewer entries were synthetic.

| **Run** | **First result** | **Evidence to review** | **Sign-off to memo** | **Result** |
| --- | --- | --- | --- | --- |
| 02 · Case 002 | 99.7 (0.1) | 96.2 (73.0) | 39.9 (34.5) | Memo |
| 03 · Case 001 | 128.8 (99.7) | — | 70.7 (67.1) | Memo |
| 04 · Case 003 | 172.8 (128.8) | 57.7 (26.7) | 9.4 (5.3) | Memo |
| 05 · Case 002 | 41.6 (0.1) | 102.4 (80.5) | 8.3 (4.3) | Memo |
| 06 · Case 004 | 122.2 (86.5) | — | — | Evidence requested |
| 07 · Case 005 | 86.5 (41.6) | — | 61.9 (57.6) | Memo |

## Isolated case comparisons

Local cold trials used a new process and an empty index on the same build. The first local batch began with three queued Case 2 sessions. The first job built the shared index. Fresh-process repeats and an immediate cold/warm pair also used Case 2. Local timings exclude process startup and use the workstation and its configured provider.

The paired local Case 2 cold request completed in 53.1 seconds. Its immediate warm follow-up crossed the 220-second cutoff without a completed result. The client detected the timeout at 225.0 seconds and excluded this attempt from latency quantiles.

The two Case 2 jobs queued behind the first indexing request reused the index. They waited up to 149.6 seconds before their own handler could start.

The one-session live pilot reached first evidence in 47.2 seconds, reviewer entry in 23.3 seconds after evidence, and a final memo in 3.4 seconds after synthetic sign-off.

## Earlier single-case baseline

Five Case 2 runs reached underwriter review. Policy-index state was unrecorded. During the initial startup probe, the Space became reachable about 20.5 seconds after the first check.

| **Trial** | **To evidence (s)** | **Evidence to review (s)** | **Active total (s)** |
| --- | --- | --- | --- |
| Initial run | 45.20 | 20.70 | 65.90 |
| Repeat 1 | 50.46 | 20.69 | 71.15 |
| Repeat 2 | 38.48 | 20.91 | 59.39 |
| Repeat 3 | 40.64 | 21.14 | 61.78 |
| Repeat 4 | 39.74 | 15.93 | 55.67 |
| **Repeat median** | **40.19** | **20.80** | **60.59** |

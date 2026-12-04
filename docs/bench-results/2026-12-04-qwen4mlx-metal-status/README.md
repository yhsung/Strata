# Qwen4-35B-A3B MLX Metal: status and blockers

Status date: 2026-12-05 (benchmark evidence; plan date 2026-12-04).

## Source state

- HEAD: `c7a5e6b4646d43fd23885c3f98d1d4946e9de142`
- Branch: `feat/metal-qwen4-mlx-4bit`
- Task 7 worktree base: `c7a5e6b4646d43fd23885c3f98d1d4946e9de142`
- Technical facts and Task 5 report: `.superpowers/sdd/QWEN4_35B_A3B_MLX_METAL_WORKTREE_PLAN/`
- Assets root: `/Volumes/Samsung970EVOPlus/dev-projects/strata-qwen4-assets/`
- No files or sidecars were written to `Samsung980` or `HF_HOME` by this task.

## Outcome summary

| Item | Outcome |
|---|---|
| Task 5 short `[2]` GPU gate | PASS: cosine `0.9999969612635465`, KL `0.00022745892056263983`, top-1 `220/220` |
| Task 5 multi-token parity | FAIL/BLOCKED: short-32 incremental cosine `0.9950931894464904`, KL `0.022157689556479454` |
| Task 5 dense/sparse 1023/2049/4096 cases | BLOCKED, not narrowed or mocked |
| Task 6 text/server fixes | ADDRESSED; live text, stream, cancel, recovery and protocol evidence pass |
| CodeAct | BLOCKED; not run and not claimed passing |
| Resident 8096 benchmark | Observed live; short resident probes completed |
| Expert sidecar | NOT BUILT; no expert/PLE weights committed |
| Stream/PLE benchmark | NOT RUN; PLE remains resident, and no integrated Qwen4 sidecar stream path is claimed |

## Task 5 exact outcome

Task 5 implementation and GPU-backed GEMV are real, but acceptance remains blocked.
The GPU `[2]` gate passes. Required incremental multi-token cases do not meet the
unchanged parity thresholds:

- short-3 vs incremental oracle: cosine `0.99768`, KL `0.0089`
- short-32 vs incremental oracle: cosine `0.9950931894464904`, KL `0.022157689556479454`, FAIL
- pinned reference prefill vs decode: cosine `0.9961943004573548`, showing that the
  reference itself disagrees between prefill and decode for longer sequences
- GPU-vs-CPU GEMV is identical (cosine `1.0000000511948686`, KL `1.01e-06`), so
  GEMV/buffer mapping is not the root cause of the multi-token drift

Relevant commits: `4051fc6`, `73005b8`, `7303b78`, `d309e3f`, `7f43742`.
Round 5 parked acceptance in commit `7f43742`; no later Task 5 acceptance commit exists.

### Long-case blockers

The dense/sparse cases are all marked **BLOCKED**:

- 1023/1024/1025 dense: BLOCKED
- 2049/2052 sparse: BLOCKED
- 4096/4100 sparse: BLOCKED

Measured native timing:

- Round 4 post-hoist: `14.1 s/token`
- Round 5 GPU steady state: `2.3-3.0 s/token`
- 1023-token extrapolation: about 40 minutes at 2.3-3.0 s/token, or 4.0 hours at 14.1 s/token
- 2049-token extrapolation: about 1.3-1.7 hours at 2.3-3.0 s/token, or 8.0 hours at 14.1 s/token
- 4096-token extrapolation: about 2.6-3.4 hours at 2.3-3.0 s/token, or 16 hours at 14.1 s/token
- `4100` remains roughly 2.6-3.4 hours at 2.3-3.0 s/token and 16 hours under the older 14.1 s/token measurement

The 1023/2049/4096 runs were not executed because the locked gate already fails
at short-32 and re-running them would only reconfirm failure at substantial cost.
The Task 5 report states the Task 5 acceptance finding is a release blocker, not
that the implementation is numerically passing at all contexts.

## Task 6 exact outcome

Task 6 commits:

- `a5d7bc4` reserved-id decode and disconnect cancellation
- `f2e6e6c` live startup tokenizer and DONE reuse field
- `c7a5e6b` holey-pack rejection and chunk-fields DONE parsing

Round 3 re-review was `ADDRESSED`; progress records `17/17` text tests and
`91/91` related tests as pass evidence. Live 8096 text, stream, cancel and
recovery behavior was verified in the prior Task 6 work.

**CodeAct remains BLOCKED.** A 2231-prompt CodeAct run at 2.27 s/token is
approximately 84 minutes; it was not run and this report makes no PASS claim.

## Live 8096 resident evidence

One model/server process is live on port 8096. No 8095 process was stopped or
otherwise touched.

Health response:

```json
{"status":"ok","max_context":8192,"model":"qwen4-35b-a3b","family":"qwen4mlx","images":false,"api_key":false,"image_generation":false,"loaded":true,"service":"strata"}
```

Evidence file: `/Volumes/Samsung970EVOPlus/dev-projects/strata-qwen4-assets/bench-results/2026-12-04-qwen4mlx-metal-status/resident-8096.json`

Resident short probes completed:

| Probe | Prompt tokens | Completion tokens | Wall time | Prompt timing | Decode timing |
|---|---:|---:|---:|---:|---:|
| 8-token | 27 | 8 | 74.599 s | 54.6 s prompt | 15.431 s / 8 tokens (`1.929 s/token`) |
| 1-token | 25 | 1 | 56.019 s | 54.878 s prompt | 0.1 ms for one decode step |

Both returned HTTP 200. The 8192-context model is live and loaded.

### Resident vs stream

- **Resident benchmark:** measured above.
- **Stream benchmark:** not run.
- **Reason:** Task 5/7 sidecar work was not implemented; PLE tables remain resident
  through the Reader mmap, and no real expert sidecar is integrated into the native
  Qwen4 engine.
- This is not a resident-vs-stream PASS or comparative benchmark.

## Sidecar and layout facts

The layout tool is:

`engine/metal/tools/stream_qwen4mlx.py`

It validates the real stacked-tensor shapes and writes only a metadata plan:

- gate: U32 `[256,512,256]`
- up: U32 `[256,512,256]`
- down: U32 `[256,2048,80]`
- 40 layers x 256 experts
- stacked experts: approximately 16.6 GB
- PLE: 16 head tables, approximately 10 million rows each, U32 weights plus BF16 scales/biases
- PLE total: approximately 11.5 GB; resident-only, no PLE sidecar

Layout plan: `/Volumes/Samsung970EVOPlus/dev-projects/strata-qwen4-assets/bench-results/2026-12-04-qwen4mlx-metal-status/qwen4mlx-sidecar-plan.json`

The sidecar was **not built**. Therefore no expert or PLE row verification against
sidecar bytes is applicable, and no model weight or sidecar was committed.
Existing stream code was not changed: the Task 7 scope is resident benchmarking
and layout/status reporting, while integrated expert-sidecar streaming remains
outside the completed work.

## P0 / P2 blockers

### P0

- Task 5 acceptance: required dense/sparse and incremental multi-token parity is
  not passing; short-32 remains at cosine `0.995093`, below the `0.999` gate.
- Long-case parity work is not safely runnable within session limits and remains
  blocked even with the GPU implementation.

### P2

- CodeAct 2231-prompt validation remains BLOCKED, no PASS claim.
- Sparse PLE/attention 2049+/4096 contexts remain structurally unverified; Task 5
  parked indexer and block-RoPE concerns before trusted run.
- Resident vs stream comparison remains unavailable because no real integrated
  expert sidecar was built.

## No fake PASS

No mock, placeholder, narrowed threshold, or fake sidecar row verification is
reported. The resident HTTP 200 evidence and the Task 5/6 blockers are the real
observed state.

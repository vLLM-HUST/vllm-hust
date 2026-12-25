# Opt-in recovery of the non-driver TP2 worker on Ascend

This fork supports an experimental single-service recovery path for local,
stateless BERT text pooling. It is disabled by default. Validate the platform
plugin, model and deployment in an isolated test service before use.

Set `HUST_EXPERIMENTAL_TP2_REJOIN=1` and `VLLM_WORKER_MULTIPROC_METHOD=spawn`
in the service environment. Use an Ascend worker with the standard multiprocessing
executor, two local NPUs, a BERT pooling model, eager execution, synchronous
scheduling, and no prefix cache. Example arguments for an existing local model

```shell
vllm serve "$MODEL" --runner pooling --host 127.0.0.1 \
  --tensor-parallel-size 2 --distributed-executor-backend mp \
  --enforce-eager --no-enable-prefix-caching --no-async-scheduling
```

The feature rejects incompatible executor configurations, including data or
pipeline parallelism, LoRA and KV or encoder-cache transfers. Do not combine
it with a standby gateway that treats worker death as permanent instance loss.
Leave the variable unset for ordinary full-service recovery.

## Scope and failure handling

The executor may replace rank 1 after an idle exit or an execution error
reported by rank 1 after both responses have arrived. The failed batch and
other outstanding scheduler requests receive errors. The executor never replays
them. Requests arriving during repair may wait for the entire recovery window.
Budget client timeouts accordingly. HTTP liveness alone does not establish
model readiness. Require an authenticated inference request and compare its
result with a trusted reference.

The surviving process keeps its loaded parameters, destroys the old process
groups, joins a fresh HCCL group and updates direct model-layer references to
the TP coordinator. The executor creates a new broadcast queue and replaces
the missing rank's response queue. A two-rank reduction checks group membership
before the engine resumes. Logs prefixed with `REJOIN` distinguish launch,
queue readiness, and group validation. The synchronization and reduction run
only during repair.

Two repairs are allowed per executor. Driver loss, in-flight process death,
unresolved work, failed initialization and failed group checks require service
recovery. A 155-second emergency deadline exits the core if a rendezvous stalls.
Keep external supervision and child reaping in place. No state migration is
provided for generation, arbitrary cached group references, device or host
failures. The surviving process must be able to synchronize its own device.

## Optional CPU preload

Set `HUST_TP2_CPU_PRELOAD=1` alongside `HUST_EXPERIMENTAL_TP2_REJOIN=1`
to launch two additional CPU processes during startup, one per permitted
repair. Both flags default to off. The new flag alone has no effect.
The processes import Python dependencies in parallel with the active workers.
They do not construct a model, join a group or run the worker loop until
the old peer has exited. The executor verifies the child's PID, then sends
the current configuration (including the resolved cache layout), fresh
rendezvous and queue handle. An early fault can still wait for imports.
Unused children receive EOF on shutdown. A dead slot falls back to a fresh
spawn. An ambiguous handoff fails closed and needs external supervision.

Budget additional CPU time at startup and host memory. In the small two-card
test the two waiting children used about 1.4 GiB of combined proportional
set size. Check host memory headroom, including pinned allocations, on the
target system. This observation is workload-specific. No extra NPU is
requested. Check device activity and verify embeddings after repair.
Unset the preload flag and restart to restore spawn-on-failure behavior.

## Optional CPU import ahead

For the same configuration, set `HUST_TP2_IMPORT_AHEAD=1` in addition to
both switches above. This experimental path is off by default. It was tested
with vllm-ascend 0.32.0rc1+hust.cann91.tp2.1 on Ascend 910B2. Check backend
compatibility before opting in. The two parked children used about 1.72 GiB
combined PSS in the small BERT test. Allow extra host memory and startup CPU.

The child imports backend dependencies before the handoff. During this
CPU-only phase the optional FLA shared-memory tuning probe uses conservative
settings to avoid opening a device. The child freezes its CPU import graph
before receiving the final layout. New device and model objects remain
collectible. After a fenced execution failure the parent explicitly retires
rank 1. This rank exits immediately after worker shutdown and skips interpreter
exit callbacks. Do not use with plugins requiring Python atexit hooks.
Ordinary shutdown and parent loss retain their existing semantics.

Leave CPU binding at its normal setting unless the deployment has an
incompatible NUMA mask. If binding consistently fails, test the separate
backend option `--additional-config '{"enable_cpu_binding":false}'`.
Unset the import-ahead switch and restart to return to CPU preload alone.

## Dedicated hardware regression

On two reserved NPUs with an isolated test environment, set
`TP2_TEST_MODEL` to an absolute local BERT embedding model directory.
Run `.venv/bin/python -m pytest tests/v1/executor/check_ascend_tp_rejoin.py`.
The test injects an exception after rank 1 computes a batch and compares
the recovered embedding with the original result. Run only on a test server.

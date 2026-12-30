# Does Thinkingless fusion help a coding agent on a B70?

This experiment compares the time to a passing Python solution. It adds a second, optional patch for B-Line v1.5.0 and a local benchmark. The existing patch and benchmark archive stay unchanged. No B70 performance result is claimed.

## What changes

For eligible TP1 output projections the fused gate computes 16 FP32 partial dot products per row from gated BF16 values. Post-norm applies the rank-one update before BF16 rounding. This can skip two standalone adapter kernels at each of ten projections. Layer 51 keeps its existing path. Summation order changes, so verify correctness as well as latency.

## Set up the experiment

Use the [original instructions](../README.md) with a disposable checkout of B-Line at `6325dd2d603293c9de4b4dcf9934f8869b109269`. After applying the original adapter patch and **before building**, run these commands from the engine directory. Set `PATCH_REPO` to the absolute path of this repository.

```bash
git apply --check "$PATCH_REPO/experiments/thinkingless-fusion.patch"
git apply "$PATCH_REPO/experiments/thinkingless-fusion.patch"
```

Build once in a fresh directory with tests enabled. Run the existing host and GPU tests. The GPU test now also checks partials, residuals and the next quantized activations on an exact fixture with 1, 17, 24 and 40 rows. A real model still needs separate checks for logit drift, draft acceptance and task success.

Use the same binary and the same model, drafter, context, graph and cache settings for all runs. Use TP1, full QAT, oneDNN and INT4 KV. Start one server at a time. Restart it after changing the environment.

| Label | `XEN_MUSE_THINKINGLESS_ADAPTER` | `XEN_MUSE_THINKINGLESS_FUSE` |
| --- | --- | --- |
| `base` | unset | `0` |
| `adapter` | original PEFT directory | `0` |
| `fusion` | same PEFT directory | `1` |

The label only describes the running server. Check both adapter logs for activation and check the fusion run for `selecting fused Thinkingless o_proj`. If it never appears, discard that comparison. For performance claims, verify GPU dispatch in a separate trace. Disable profiling during timed runs.

## Run the benchmark

Use Python 3.12+ on a disposable Linux host with local Docker at `/var/run/docker.sock` and an already cached, trusted `python:3.12-slim` image. The runner resolves the local image ID and uses `--pull=never`. Set `--image` to use another local Python 3.12 image. The endpoint is fixed to loopback with default port 8000 and model `muse`.

Generated Python is untrusted. The runner sends each submission by stdin to a fresh, resource-limited, non-root container with no network or host mounts, a read-only root and a temporary work directory. There is no host execution fallback. Use an isolated test machine without secrets. The candidate and grader share a Python process inside the container, so this is unsuitable for adversarial submissions.

From `experiments/`, first run the offline tests. They need no GPU, Docker, model or Python packages.

```bash
python3 -B -m unittest -v test_agent_bench
```

Run each labeled command **only after starting the matching server**. Use fresh output filenames. Keep the repository’s original `benchmark.zip` at the root.

```bash
python3 agent_bench.py base base.jsonl --rounds 5
python3 agent_bench.py adapter adapter.jsonl --rounds 5
python3 agent_bench.py fusion fusion.jsonl --rounds 5
python3 agent_bench.py compare base.jsonl adapter.jsonl fusion.jsonl
```

Each run performs an untimed grader check and warm-up request. Use equally warm servers and isolated caches. For small effects, repeat in rotated server order and inspect cached prompt tokens. Treat five rounds as a first check. The comparison rejects incomplete runs and mismatches in task suite, image, model label, mode, budget, effort, seed or repetitions. It cannot verify server-side flags.

## What counts as a pass?

| Task | Starting point | Checks |
| --- | --- | ---: |
| Scheduler | Repository prompt and original test class, with submission format adapted | 19 |
| Retry delay | Repair exponential backoff and Retry-After handling | 5 |
| TTL cache | Repair replacement, expiry and falsy values | 5 |

Each task starts a fresh conversation. The default mode asks for one `run_tests` call with a full replacement module per turn. The runner returns failures to the model for another edit. It stops on a full pass, truncation, three turns or **8,192 total completion tokens per task**, including retries and any reasoning counted by the server. Missing or invalid usage aborts the run. Default effort is high, temperature 0 and seed 42. A candidate timeout after 35 seconds counts as a failed attempt. Server and infrastructure errors invalidate the run.

For a server without tool support, use `--mode code` on all variants to submit fenced Python. Only tools mode measures valid tool submissions. Each JSONL row records one trial, including per-turn timings, usage and test counts. Generated code and reasoning are omitted.

**Read the adapter vs fusion comparison first.** Solved tasks per hour includes failures, retries, model time and grading overhead. The paired median reports seconds saved by fusion only where both variants passed the same task and round. Check pass counts, valid submissions per turn, truncations, total tokens and API time alongside it. Base vs adapter measures the larger change from enabling Thinkingless. A run with fewer tokens or a faster grader alone cannot establish a GPU speedup.

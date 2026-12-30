# Muse Glimmer Thinkingless support for B-Line (experimental)

model downloaded from: https://huggingface.co/Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless

An opt-in **single-GPU** B-Line runtime patch that applies [Ash-Eriga’s Muse Glimmer 1.5 Thinkingless adapter](https://huggingface.co/Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless) to the existing Muse model at inference time. The release artifact is source code, not a model or a GGUF. The Thinkingless tensors retain their separate BF16 factors rather than being rounded into the base model’s INT4 grid. This is not a claim of equivalence to the author’s merged BF16 or quantized GGUF model.

## Apply and run

1. Start with [B-Line v1.5.0](https://github.com/nxtlvlyt/b-line/tree/v1.5.0), commit `6325dd2d603293c9de4b4dcf9934f8869b109269`. Run `git apply --check /path/to/bline-v1.5.0-thinkingless.patch`, then `git apply /path/to/bline-v1.5.0-thinkingless.patch` in that checkout.
2. Build using B-Line’s oneAPI workflow. Use its published [Muse Glimmer B-Line packs](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line), not a GGUF. The verified configuration used W4-g32 with full QAT-g256, DBlaze-P8, INT4 KV, one slot, and 65,536-token context. See [the upstream Muse guide](https://github.com/nxtlvlyt/b-line/blob/v1.5.0/docs/muse-gpu-preview.md) for pack / drafter setup.
3. Get the two files in `adapters/peft/` from [the original adapter revision](https://huggingface.co/Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless/tree/325052c22982f6ac596b5b642ebf0f70e5bbbc28/adapters/peft). Mount or copy that directory into the server’s environment. Add `XEN_MUSE_THINKINGLESS_ADAPTER=/path/to/peft-directory` and `--tp 1` to the **patched** B-Line startup. Unset the variable for regular Muse. It is not a `--lora` alias. Expect an `adapter active` startup message listing 11 projections.

The patch includes host and device tests. The workstation-only launcher, custom container packaging, and local paths are excluded. On builds where the oneAPI link needs an explicit TBB search path, use a linker `-rpath-link` to the installed TBB library directory. For a relocated runtime, keep the B-Line shared kernel libraries discoverable. These were local build adjustments, not required changes to model semantics.

## Benchmarks: B-Line Muse vs. B-Line Thinkingless

**Thinkingless finished this coding task 28–31% sooner and generated 31–33% fewer tokens.** All four completed answers passed 19/19 tests. Regular Muse decoded slightly faster in tokens per second; Thinkingless finished sooner because it generated fewer tokens.

**Task:** Implement a Python dependency scheduler with worker limits, priorities, cycle detection, failure propagation, and zero-duration jobs. The grader covers 200 randomized DAGs and includes 100,000-task stress cases. **Setup:** One Intel Arc Pro B70, one request at a time, identical B-Line build and Muse QAT base, DBlaze-P8 on both, 65,536-token context, temperature 0, seed 42, and the same 566-token prompt with no cached prompt tokens. Only the Thinkingless adapter changed. One run per variant and effort at each output cap.

### 24,576-token output cap

| Effort | Variant | Time to first token | Time to first code | Total response time | Output tokens | Decode tok/s | Tests passed |
|---|---|---:|---:|---:|---:|---:|---:|
| `high` | Regular Muse | 0.242 s | 65.13 s | 67.28 s | 9,374 | 139.8 | 19/19 |
| `high` | **Thinkingless** | 0.246 s | **43.63 s** | **46.37 s** | **6,321** | 137.0 | 19/19 |
| `xhigh` | Regular Muse | 0.248 s | 114.00 s | 116.33 s | 15,419 | 132.8 | 19/19 |
| `xhigh` | **Thinkingless** | 0.253 s | **80.88 s** | **83.29 s** | **10,597** | 127.6 | 19/19 |

### 8,192-token output cap

| Effort | Variant | Total response time | Output tokens | Decode tok/s | Result |
|---|---|---:|---:|---:|---|
| `high` | Regular Muse | 61.61 s | 8,192 | 133.5 | Capped before emitting code |
| `high` | **Thinkingless** | **45.75 s** | **6,321** | 138.9 | Finished; **19/19** tests passed |
| `xhigh` | Regular Muse | 64.23 s | 8,192 | 128.0 | Capped before emitting code |
| `xhigh` | Thinkingless | 66.30 s | 8,192 | 124.0 | Capped before emitting code |

Total response time is measured from request to stream completion and excludes model loading and grading. Output tokens include reasoning and code. Decode tok/s is estimated from the first to last streamed output token, excluding time to first token. These results describe one task, not model-wide speed or quality.

[Benchmark prompt](benchmark/task.txt) · [Grader](benchmark/grade.py) · [Raw timings, test logs, and generated code](benchmark/). Generated code is test evidence; grade it in an isolated environment.

## Credits

Meta: Muse Glimmer model. Ash-Eriga: Thinkingless weight edit and adapter. nxtlvlyt/B-Line, built on Niluthon/Xenithium: inference engine and tooling. Retain the upstream `LICENSE` and `NOTICE` when redistributing source. The bundle intentionally contains no upstream model weights or adapter files.

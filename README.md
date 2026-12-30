# Muse Glimmer 1.5 30B Thinkingless support for B-Line (experimental)

model downloaded from: https://huggingface.co/Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless

An opt-in **single-GPU** B-Line runtime patch that applies [Ash-Eriga’s Muse Glimmer 1.5 30B Thinkingless adapter](https://huggingface.co/Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless) to the existing Muse Glimmer 1.5 30B model at inference time. The release artifact is source code, not a model or a GGUF. The Thinkingless tensors retain their separate BF16 factors rather than being rounded into the base model’s INT4 grid. This is not a claim of equivalence to the author’s merged BF16 or quantized GGUF model.

## How to use it

Run these steps on a Linux inference host. Already running Muse Glimmer 1.5 30B on one GPU? Reuse your existing model paths and startup options, build a separate patched server, and add the environment variable in step 4. For assisted setup, share the [agent handoff](AGENT-HANDOFF.md).

### 1. Prepare the host and model files

The tested setup used a single Intel Arc Pro B70. The [upstream requirements](https://github.com/nxtlvlyt/b-line/blob/v1.5.0/docs/muse-gpu-preview.md) include Ubuntu 26.04 or a Linux container, Linux 7.0+ with xe, Intel NEO 26.44.40734.8 and oneAPI 2026.2+. Install Git, CMake, Ninja and curl. Initialize oneAPI in Bash and check that `icpx --version` works and `sycl-ls` lists the GPU.

Get the W4-g32 text pack and full QAT-g256 overlay from the [B-Line collection](https://huggingface.co/collections/nxtlvltech/muse-glimmer-15-30b-for-intel-arc-pro-b70-b-line-6b280d38faec90e5a11d77ab) and the [DBlaze-P8 safetensors drafter](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8). Follow the publishers' access requirements. Replace the first three paths with your directories. Keep the same terminal open through step 4.

```bash
export MODEL=/path/to/muse-text-w4g32
export XEN_MUSE_QAT_DIR=/path/to/muse-text-qat/qat
export DRAFTER=/path/to/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8
export WORK="$HOME/muse-thinkingless"
mkdir -p "$WORK/peft"
cd "$WORK"
```

### 2. Download the adapter and apply the patch

Use a fresh workspace. Stop if a command fails. Download the two files from Ash-Eriga's pinned revision.

```bash
url=https://huggingface.co/Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless/resolve/325052c22982f6ac596b5b642ebf0f70e5bbbc28/adapters/peft
curl -fL "$url/adapter_config.json" -o peft/adapter_config.json
curl -fL "$url/adapter_model.safetensors" -o peft/adapter_model.safetensors
git clone https://github.com/K2adir/Muse-Glimmer-Thinkingless-support-for-B-Line.git patch
git clone --depth 1 --branch v1.5.0 https://github.com/nxtlvlyt/b-line.git engine
cd engine
git rev-parse HEAD
```

Confirm the commit is `6325dd2d603293c9de4b4dcf9934f8869b109269` before applying the patch.

```bash
git apply --check ../patch/bline-v1.5.0-thinkingless.patch &&
git apply ../patch/bline-v1.5.0-thinkingless.patch
```

### 3. Build and test

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=icpx -DXENITHIUM_BUILD_TESTS=ON
cmake --build build -j8 --target bline-server xenithium-muse-engine \
  xenithium-test-muse-thinkingless-host xenithium-test-muse-thinkingless-kernel
./build/xenithium-test-muse-thinkingless-host "$WORK/peft"
./build/xenithium-test-muse-thinkingless-kernel
```

Expect `Published adapter: 11 BF16 pairs loaded` from the host test. The kernel test needs a working Intel GPU. If the linker cannot find TBB, add `-Wl,-rpath-link,/path/to/tbb/lib` to the linker flags with the installed library path.

### 4. Start the patched server

Choose the Level Zero device index from `sycl-ls`. This example uses one slot and a 65,536-token context.

```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:0
export XEN_MUSE_QAT_FULL=1 XEN_MUSE_QAT_HEAD=1 XEN_MUSE_QAT_ONEDNN=1
export XEN_DFLASH_TREE_TEMP=1.4
export XEN_MUSE_THINKINGLESS_ADAPTER="$WORK/peft"
./build/bline-server \
  --model "$MODEL" --drafter 1 --drafter-model "$DRAFTER" \
  --drafter-int4 1 --draft-vocab 0 \
  --drafter-wide 15 --drafter-tree 7 --drafter-tree-wide 23 \
  --tp 1 --kv int4 --slots 1 --context 65536 \
  --prefix-cache-gib 4 --kv-spill-dir ram \
  --port 8000 --served-model-name muse
```

Check the log for `muse: Thinkingless adapter active (TP1, rank=alpha=1, 11 projections`. If absent, verify the patched binary, the environment variable inside the server and the two files directly inside its directory. Keep `--tp 1` and omit `--lora`.

### 5. Send a prompt and switch modes

In a second terminal on the same host:

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse","messages":[{"role":"user","content":"Write a Python function that returns the larger of two numbers."}],"max_tokens":512}'
```

Look for a completion in the JSON response. For an OpenAI-compatible client, use base URL `http://127.0.0.1:8000/v1` and model `muse`. To return to Muse Glimmer 1.5 30B without the adapter, stop the server with Ctrl+C, run `unset XEN_MUSE_THINKINGLESS_ADAPTER` in its shell and repeat the launch command.

## Benchmarks: Muse Glimmer 1.5 30B vs. Thinkingless on B-Line

**Thinkingless finished this coding task 28–31% sooner and generated 31–33% fewer tokens.** All four completed answers passed 19/19 tests. Muse Glimmer 1.5 30B decoded slightly faster in tokens per second; Thinkingless finished sooner because it generated fewer tokens.

**Task:** Implement a Python dependency scheduler with worker limits, priorities, cycle detection, failure propagation, and zero-duration jobs. The grader covers 200 randomized DAGs and includes 100,000-task stress cases. **Setup:** One Intel Arc Pro B70, one request at a time, identical B-Line build and Muse Glimmer 1.5 30B QAT base, DBlaze-P8 on both, 65,536-token context, temperature 0, seed 42, and the same 566-token prompt with no cached prompt tokens. Only the Thinkingless adapter changed. One run per variant and effort at each output cap.

### 24,576-token output cap

| Effort | Variant | Time to first token | Time to first code | Total response time | Output tokens | Decode tok/s | Tests passed |
|---|---|---:|---:|---:|---:|---:|---:|
| `high` | Muse Glimmer 1.5 30B | 0.242 s | 65.13 s | 67.28 s | 9,374 | 139.8 | 19/19 |
| `high` | **Thinkingless** | 0.246 s | **43.63 s** | **46.37 s** | **6,321** | 137.0 | 19/19 |
| `xhigh` | Muse Glimmer 1.5 30B | 0.248 s | 114.00 s | 116.33 s | 15,419 | 132.8 | 19/19 |
| `xhigh` | **Thinkingless** | 0.253 s | **80.88 s** | **83.29 s** | **10,597** | 127.6 | 19/19 |

### 8,192-token output cap

| Effort | Variant | Total response time | Output tokens | Decode tok/s | Result |
|---|---|---:|---:|---:|---|
| `high` | Muse Glimmer 1.5 30B | 61.61 s | 8,192 | 133.5 | Capped before emitting code |
| `high` | **Thinkingless** | **45.75 s** | **6,321** | 138.9 | Finished; **19/19** tests passed |
| `xhigh` | Muse Glimmer 1.5 30B | 64.23 s | 8,192 | 128.0 | Capped before emitting code |
| `xhigh` | Thinkingless | 66.30 s | 8,192 | 124.0 | Capped before emitting code |

Total response time is measured from request to stream completion and excludes model loading and grading. Output tokens include reasoning and code. Decode tok/s is estimated from the first to last streamed output token, excluding time to first token. These results describe one task, not model-wide speed or quality.

[Download the benchmark files](benchmark.zip) and extract the archive. It contains the prompt, grader, raw timings, test logs and generated code. Run the grader in an isolated environment.

## Credits

Meta: Muse Glimmer 1.5 30B model. Ash-Eriga: Thinkingless weight edit and adapter. nxtlvlyt/B-Line, built on Niluthon/Xenithium: inference engine and tooling. Retain the upstream `LICENSE` and `NOTICE` when redistributing source. The bundle intentionally contains no upstream model weights or adapter files.

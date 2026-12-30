# Agent handoff for Muse Glimmer Thinkingless on B-Line

Give this document and the [README](README.md) to an agent with access to your Linux inference host. Ask it to check prerequisites, build a separate server and report the test results. Provide the model paths and specify which downloads and service changes you authorize.

## Scope

The patch applies Ash-Eriga's adapter at inference time on Muse Glimmer 1.5 30B. It uses separate BF16 rank-one updates on ten attention output projections at zero-based layers 3, 7, 11, 15, 19, 23, 27, 31, 35 and 39 and the attention gate at layer 51. Keep the existing base, QAT overlay and drafter. Use one GPU and rank and alpha of 1.

## Agent runbook

1. Check the GPU, disk space, oneAPI environment and model directories. Locate the user's existing startup configuration. Keep the original checkout and running services intact. Check available GPU memory and choose a free port for a test instance.
2. Follow the [setup guide](README.md#how-to-use-it) using the pinned B-Line commit and adapter revision. In a container, mount the PEFT directory and set the environment variable inside the container. Never commit model files, local paths or credentials.
3. Run `git apply --check` before applying the patch. For a macOS source review, stop after checking the diff. On Linux, build the server and run both tests. Pass the actual adapter directory to the host test. The patched server also supports `--plan` for validation without opening a GPU.
4. Start with `--tp 1`. Record the startup line showing 11 projections and send a chat request. A reply alone cannot confirm adapter activation. Report the device, version, launch flags, test results and any skipped steps.
5. Compare against Muse Glimmer 1.5 30B without the adapter by stopping the test server, unsetting `XEN_MUSE_THINKINGLESS_ADAPTER` and restarting with the same flags. Hold the prompt, seed, sampling settings, context and output cap constant. Check completion and correctness before comparing timings.
6. For rollback, stop the test instance and resume the original launch configuration.

## Evidence and limits

The original single Arc Pro B70 run covered host validation, device rank-one math, adapter on/off, graph and no-graph smoke checks and a real reply with DBlaze at a configured 65,536-token context. The [benchmark tables](README.md#benchmarks-muse-glimmer-15-30b-vs-thinkingless-on-b-line) cover one scheduler task. All four completed answers at the larger cap passed 19/19 tests. The time reduction came from shorter responses. These runs establish neither full-context accuracy nor parity with the merged BF16 or GGUF release.

Retain LICENSE, NOTICE and the upstream credits when redistributing the source.

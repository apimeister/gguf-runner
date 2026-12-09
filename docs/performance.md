# Performance Notes (Historical)

This document summarizes benchmark snippets that previously lived in `README.md` and `test.md`.

These numbers are useful as historical reference points, not as strict apples-to-apples benchmarks across machines.

## Benchmark Table Template

Use this section as a starting point for structured performance collection.

### Host Profiles

| host_id | os | cpu | cores | memory gb | notes |
|---|---|---|---|---:|---|
| mac-m2-24g | macOS 15.3 | Apple M2 | 8 | 24 | laptop |
| mac-m4-32g | macOS 15.3 | Apple M4 | 10 | 32 | laptop |
| mac-m5-32g | macOS 26.5 | Apple M5 | 10 | 32 | laptop |
| lnx-n150-12g | Gentoo Linux | Intel N150 | 4 | 12 | Beelink ME mini |
| lnx-1340p-32g | Fedora 14 | Intel i5-1340P | 16 | 32 | Framework 13 |
| lnx-13600k-8g | Ubuntu 24.04 | Intel i5-13600K | 20 | 8 | |
| lnx-125h-32g | Gentoo Linux | Intel Ultra 125h | 18 | 32 | Minisforum M1 Pro-125H |
| lnx-9700-64g | Ubuntu 24.04 | AMD Ryzen 7 PRO 8700GE | 16 | 64 | Hetzner AX42 |

### Prompts

#### png_to_jpeg_v1
  "Can you write me a programm in Rust that can convert PNG images to JPEG"

```bash
gguf-runner --model Qwen3-4B-Instruct-2507-Q4_K_M.gguf --prompt "Can you write me a programm in Rust that can convert PNG images to JPEG" --temperature=0 --show-tokens --show-timings
```

#### image_v1
  "Describe the content of this image."

```bash
gguf-runner --model ./Qwen3.5-2B-Q4_K_M.gguf --image ./regression/IMG_0138.jpg --prompt 'Describe the content of this image.' --show-tokens --show-timings
```

### Benchmark Runs - Current Models

| date | model | host_id | prompts | tokens/sec | runtime sec | notes |
|---|---|---|---|---:|---:|---|
| 2026-02-15 | gemma-3-4b-it-Q4_K_M.gguf | lnx-13600k-8g | png_to_jpeg_v1 | 3.106 | 317.936 | |
| 2026-02-15 | gemma-3-4b-it-Q4_K_M.gguf | lnx-1340p-32g | png_to_jpeg_v1 | 3.522 | 275.898 | |
| 2026-03-07 | gemma-3-4b-it-Q4_K_M.gguf | mac-m2-24g | png_to_jpeg_v1 | 5.483 | 186.410 | |
| 2026-03-08 | gemma-3-4b-it-Q4_K_M.gguf | lnx-9700-64g | png_to_jpeg_v1 | 6.402 | 117.833 | |
| 2026-02-15 | gemma-3-4b-it-Q4_K_M.gguf | mac-m4-32g | png_to_jpeg_v1 | 6.894 | 147.734 | |
| 2026-02-15 | gemma-3-4b-it-Q4_K_M.gguf | mac-m4-32g | image_v1 | 7.469 | 136.642 | |
| 2026-02-15 | Meta-Llama-3-8B-Instruct-Q4_K_M.gguf | mac-m4-32g | png_to_jpeg_v1 | 2.770 | 135.304 | |
| 2026-02-15 | Meta-Llama-3-8B-Instruct-Q4_K_M.gguf | lnx-13600k-8g | png_to_jpeg_v1 | 3.109 | 124.928 |
| 2026-02-15 | Meta-Llama-3-8B-Instruct-Q4_K_M.gguf | lnx-1340p-32g | png_to_jpeg_v1 | 3.292 | 111.207 | |
| 2026-03-08 | Meta-Llama-3-8B-Instruct-Q4_K_M.gguf | lnx-9700-64g | png_to_jpeg_v1 | 4.731 | 88.306 | |
| 2026-02-15 | Qwen3-Coder-Next-Q4_K_M.gguf | lnx-n150-12g | png_to_jpeg_v1 | 0.409 | 2240.847 | |
| 2026-02-15 | Qwen3-Coder-Next-Q4_K_M.gguf | lnx-125h-32g | png_to_jpeg_v1 | 2.228 | 369.767 | |
| 2026-03-08 | Qwen3-Coder-Next-Q4_K_M.gguf | mac-m4-32g | png_to_jpeg_v1 | 4.981 | 253.543 | |
| 2026-03-08 | Qwen3-Coder-Next-Q4_K_M.gguf | lnx-9700-64g | png_to_jpeg_v1 | 6.848 | 178.041 | |
| 2026-02-16 | Qwen3-235B-A22B-Instruct-2507-Q4_K_M.gguf | lnx-9700-64g | png_to_jpeg_v1 | 0.652 | 1125.015 | |
| 2026-03-07 | Qwen3.5-0.8B-Q4_K_M.gguf | lnx-n150-12g | png_to_jpeg_v1 | 4.456 | 110.072 | |
| 2026-03-07 | Qwen3.5-0.8B-Q4_K_M.gguf | mac-m2-24g | png_to_jpeg_v1 | 22.116 | 22.764 | |
| 2026-03-07 | Qwen3.5-0.8B-Q4_K_M.gguf | lnx-9700-64g | png_to_jpeg_v1 | 22.156 | 101.068 | |
| 2026-03-07 | Qwen3.5-0.8B-Q4_K_M.gguf | mac-m4-32g | png_to_jpeg_v1 | 34.652 | 14.941 | |
| 2026-07-11 | Qwen3.5-0.8B-Q4_K_M.gguf | mac-m5-local | png_to_jpeg_v1 | 51.508 | 4.467 | local release build |
| 2026-03-07 | Qwen3.5-2B-Q4_K_M.gguf | lnx-n150-12g | png_to_jpeg_v1 | 1.936 | 239.441 | |
| 2026-03-08 | Qwen3.5-2B-Q4_K_M.gguf | lnx-9700-64g | png_to_jpeg_v1 | 10.333 | 163.418 | |
| 2026-03-07 | Qwen3.5-2B-Q4_K_M.gguf | mac-m2-24g | png_to_jpeg_v1 | 10.774 | 47.773 | |
| 2026-03-07 | Qwen3.5-2B-Q4_K_M.gguf | mac-m4-32g | png_to_jpeg_v1 | 15.915 | 33.569 | |
| 2026-03-07 | Qwen3.5-2B-Q4_K_M.gguf | mac-m4-32g | image_v1 | 16.418 | 62.619 | |
| 2026-07-11 | Qwen3.5-2B-Q4_K_M.gguf | mac-m5-local | png_to_jpeg_v1 | 28.079 | 7.472 | local release build |
| 2026-07-11 | Qwen3.5-2B-Q4_K_M.gguf | mac-m5-local | image_v1 | 22.608 | 23.738 | local release build |
| 2026-03-11 | Qwen3.5-35B-A3B-Q4_K_M.gguf | mac-m4-32g | image_v1 | 7.210 | 103.316 | |
| 2026-09-10 | MiniCPM-V-4_6-Q4_K_M.gguf | mac-m5-32g | png_to_jpeg_v1 | 56.578 | 3.320 | stops early, see 2026-09-10 notes |
| 2026-09-10 | MiniCPM-V-4_6-Q4_K_M.gguf | mac-m5-32g | image_v1 | 206.180 | 18.744 | 10 LLaVA-UHD views, 630 image tokens |
| 2026-09-10 | gemma-3-4b-it-qat-Q4_K_M.gguf | mac-m5-32g | png_to_jpeg_v1 | 9.203 | 25.023 | QAT weights |
| 2026-09-10 | gemma-3-4b-it-qat-Q4_K_M.gguf | mac-m5-32g | image_v1 | 7.718 | 244.431 | 3 pan-and-scan views, 768 image tokens |
| 2026-09-10 | Qwen3.5-2B-Q4_K_M.gguf | mac-m5-32g | image_v1 | 27.279 | 33.667 | re-baseline on the same revision |


### Benchmark Runs - Older Models

| date | model | host_id | prompts | tokens/sec | runtime sec | notes |
|---|---|---|---|---:|---:|---|
| 2026-02-15 | Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf | mac-m4-32g | png_to_jpeg_v1 | 1.251 | 421.389 | |
| 2026-02-15 | Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf | lnx-1340p-32g | png_to_jpeg_v1 | 1.798 | 289.223 | |
| 2026-02-15 | Qwen3-0.6B-Q4_K_M.gguf | lnx-n150-12g | png_to_jpeg_v1 | 6.236 | 179.751 | |
| 2026-02-15 | Qwen3-0.6B-Q4_K_M.gguf | lnx-1340p-32g | png_to_jpeg_v1 | 11.510 | 97.513 | |
| 2026-02-16 | Qwen3-0.6B-Q4_K_M.gguf | lnx-125h-32g | png_to_jpeg_v1 | 15.763 | 54.392 | |
| 2026-02-15 | Qwen3-0.6B-Q4_K_M.gguf | mac-m4-32g | png_to_jpeg_v1 | 24.575 | 46.232 | |
| 2026-02-15 | Qwen3-0.6B-Q4_K_M.gguf | lnx-9700-64g | png_to_jpeg_v1 | 27.721 | 41.037 | |
| 2026-02-15 | Qwen3-4B-Instruct-2507-Q4_K_M.gguf | lnx-n150-12g | png_to_jpeg_v1 | 1.607 | 528.286 | |
| 2026-02-15 | Qwen3-4B-Instruct-2507-Q4_K_M.gguf | lnx-13600k-8g | png_to_jpeg_v1 | 3.836 | 221.583 | |
| 2026-02-15 | Qwen3-4B-Instruct-2507-Q4_K_M.gguf | lnx-1340p-32g | png_to_jpeg_v1 | 4.237 | 200.740 | |
| 2026-02-15 | Qwen3-4B-Instruct-2507-Q4_K_M.gguf | mac-m4-32g | png_to_jpeg_v1 | 4.881 | 175.791 | |
| 2026-02-15 | Qwen3-4B-Instruct-2507-Q4_K_M.gguf | lnx-125h-32g | png_to_jpeg_v1 | 5.020 | 169.513 | |
| 2026-02-15 | Qwen3-4B-Instruct-2507-Q4_K_M.gguf | lnx-9700-64g | png_to_jpeg_v1 | 6.462 | 132.128 | |
| 2026-02-15 | Qwen3-30B-A3B-Instruct-2507-Q4_K_S.gguf | lnx-n150-12g | png_to_jpeg_v1 | 1.602 | 609.450 | |
| 2026-02-15 | Qwen3-30B-A3B-Instruct-2507-Q4_K_S.gguf | mac-m4-32g | png_to_jpeg_v1 | 3.625 | 268.448 | |
| 2026-02-15 | Qwen3-30B-A3B-Instruct-2507-Q4_K_S.gguf | lnx-125h-32g | png_to_jpeg_v1 | 5.010 | 256.944 | |
| 2026-02-15 | Qwen3-30B-A3B-Instruct-2507-Q4_K_S.gguf | lnx-9700-64g | png_to_jpeg_v1 | 7.287 | 154.820 | |
| 2026-03-11 | Qwen3-VL-2B-Instruct-Q4_K_M.gguf | mac-m4-32g | image_v1 | 15.784 | 71.829 | |
| 2026-03-11 | Qwen3-VL-30B-A3B-Instruct-Q4_K_M.gguf | mac-m4-32g | image_v1 | 6.952 | 228.771 | |

## Image Benchmarks (2026-09-10, mac-m5-32g)

Run after MiniCPM-V 4.6 support and the Gemma3 image-processing change landed, both with the
`png_to_jpeg_v1` and `image_v1` commands exactly as defined above. Two trials each, back to back,
with the faster run recorded and its own tokens/sec taken from that same trial.

### What `achieved tok/s` counts

The runner starts its decode clock once the prompt is consumed, then divides by `pos - 1`, which
counts the prompt as well as the generated tokens. Throughput therefore rises with prompt length,
and an `image_v1` row is not comparable to a `png_to_jpeg_v1` row for the same model: MiniCPM-V's
206 tok/s mostly reflects its 630 image tokens crossing a decode-only clock. `runtime sec` is wall
time for the whole process, including model load, and is the column to compare.

### Per-model observations

- **MiniCPM-V 4.6 on `png_to_jpeg_v1`** emits a `<tool_call>` stub with a short step list and stops,
  rather than writing the program. Its 3.3 s is an early stop, not throughput on the workload the
  other rows measure.
- **MiniCPM-V 4.6 on `image_v1`** plans 10 views (overview plus a 3x3 LLaVA-UHD grid) for the
  4032x3024 source, 63 tokens per view.
- **Gemma3 on `image_v1`** plans 3 pan-and-scan views, 768 image tokens. The older
  `gemma-3-4b-it-Q4_K_M` row on `mac-m4-32g` used different weights, a different machine, and a
  different revision, so the two image rows describe different amounts of work.
- **Gemma 4 E2B** does not load: `tensor token_embd.weight has 402653184 elements, expected
  1073741824`. It is a separate architecture from Gemma3 and has no vendor support.

### Trial spread

Consecutive trials varied well beyond the differences between adjacent table rows, matching the
thermal caveat recorded for the audio work:

| model | prompts | trial 1 | trial 2 | spread |
|---|---|---:|---:|---:|
| MiniCPM-V-4_6-Q4_K_M | image_v1 | 18.744 s | 19.758 s | 5% |
| Qwen3.5-2B-Q4_K_M | image_v1 | 33.667 s | 51.524 s | 53% |
| gemma-3-4b-it-qat-Q4_K_M | image_v1 | 253.962 s | 244.431 s | 4% |

The Qwen3.5-2B spread came from a machine already warm from the preceding runs. Treat single rows
in this table as order-of-magnitude indicators.

## x86-64 Kernels (2026-12-09, lnx-9700-64g)

Host `lnx-9700-64g`: AMD Ryzen 7 PRO 8700GE, 8 cores / 16 threads, AVX-512 with VNNI, 1 MiB L2 per
core, 16 MiB shared L3, dual-channel DDR5. Model: `MiniCPM-V-4_6-Thinking-Q6_K.gguf` with its F16
sidecar. The CLI is an `x86-64-v4` release build. The host runs a photo captioning job; every
figure is a single trial at `SCHED_IDLE` inside that job's 60-second pause between photos.

### Runs

`text` is `png_to_jpeg_v1` with `--max-tokens 200 --context-size 4096 --temperature 0`. `long` is
the first 6,000 bytes of this file plus a one-line question (about 3,500 prompt tokens) with
`--max-tokens 64 --context-size 8192`. `image` is `image_v1` with `--max-tokens 1
--context-size 16384`: 10 views, 640 image tokens. Decode figures are `transformer_total /
forward_passes` from `--profiling`.

| run | measure | rev 383e992 | this revision |
|---|---|---:|---:|
| text, 16 threads | decode, ms per token | 47.1 | 21.9 |
| text, 16 threads | CPU seconds, whole run | 127.5 | 61.9 |
| text, 8 threads | decode, ms per token | | 21.8 |
| text, 8 threads | CPU seconds, whole run | | 35.1 |
| long | whole run, seconds | 121.3 | 34.3 |
| long | decode, ms per token | 141.9 | 25.2 |
| image, 16 threads | whole run, seconds | 87.4 | 38.3 |
| image, 16 threads | CPU seconds, whole run | 817.8 | 470.2 |
| image, 8 threads | whole run, seconds | | 37.3 |
| image, 8 threads | CPU seconds, whole run | | 253.1 |

The `long` run at rev 383e992 lasts past the pause and shares the CPUs with the photo job for its
second half, which includes its decode phase.

Three questions about one image through `EmbeddedRuntime::generate_with_image` (no-think mode, the
same 10-view image) take 31.7 s, 5.3 s, and 5.4 s: the first call encodes the image, the next two
take its views from the runtime's `ImageViewCache`.

### What the x86-64 paths do

- **Tied output head.** A model without `output.weight` multiplies the stored K-quant
  `token_embd.weight` through the multi-row int8 kernel on CPUs with VNNI: 208 MB per token for
  this model. Other CPUs multiply the 1,016 MB F32 copy that also serves embedding lookups. With
  the F32 head and every other path of this revision, `text` decodes at 34.5 ms per token.
- **Q6_K int8 kernel.** `vec_dot_q6_k_4rows_x86_vnni_prequant!` unpacks 32 weights per step,
  multiplies them with one 256-bit `vpdpbusd`, and accumulates scaled floats in eight lanes per
  row; a row leaves the vector registers once, at its end. The AVX-VNNI and AVX-512-VNNI kernels
  share that body.
- **KV-cache attention.** `dot_turboquant_head_avx512` and `axpy_turboquant_head_avx512` decode
  16 two-bit codes and 16 sign bits per step on CPUs with AVX-512F.
- **Batched matmul.** `matmul_quantized_batch_dequantized` gives each task a band of weight rows
  whose F32 tile stays in L2, walks a shared block of activation rows that stays in L3, and takes
  one weight row against four activation rows per kernel call (`dot_f32_avx2_1x4_ptr`). Each
  result has the bits of one `dot_f32_simd` call. Vision encoders and K-quant prefill use it.
- **Activations.** `silu_and_mul_inplace`, `sigmoid_mul_inplace`, the SSM convolution SiLU, and
  the SSM head norm use an AVX2 `exp` with the range reduction and degree-5 polynomial of the
  NEON kernels.

### Where the time goes

- **Decode** streams 616 MB of Q6_K weights per token (408 MB for the layers, 208 MB for the
  head) and is bound by memory.
- **Threads**: one thread per core matches two on wall time for `text` and for `image`, at 35
  against 62 and 253 against 470 CPU seconds.
- **Image run**: model load takes 2 s, the vision encoder 24 s with 14 to 15 CPUs busy, and the
  language-model prefill of the 700 image and prompt tokens 9 s with 9 CPUs busy. Encoder
  self-attention (`encoder_self_attention_portable`: 72-wide dots and a scalar `expf` per key)
  accounts for 110 of the run's 470 CPU seconds.
- **Greedy output** follows the float summation order of the kernels: this revision and rev
  383e992 produce different continuations of the same prompt on this host, and the int8 head
  leaves the `text` continuation unchanged against the F32 head. AArch64 arithmetic is the same
  in both revisions.

## Audio Pipeline (2026-08-22, mac-m5-32g)

Host `mac-m5-32g` (Apple M5, 4 performance + 6 efficiency cores, per
`hw.perflevel0/1.physicalcpu`). Model: official
`Qwen3-ASR-1.7B-Q8_0.gguf` with its `mmproj` sidecar. Speech generated with `say` at 16 kHz mono.
All model-run figures are min-of-N with the model's page cache pre-warmed.

### Log-Mel front end

`extract_whisper_log_mel_windows` A/B, both implementations built from the same tree and measured
back to back, 15 repetitions, min. Output is byte-identical between the two (verified over 4.25M
feature values).

| audio | serial recursive FFT | parallel table FFT | speedup |
|---|---:|---:|---:|
| 1 s | 2.11 ms | 0.79 ms | 2.7x |
| 10 s | 11.28 ms | 1.65 ms | 6.8x |
| 30 s | 34.21 ms | 4.28 ms | 8.0x |
| 300 s | 346.4 ms | 40.25 ms | 8.6x |

Short clips gain least because 101 frames cannot fill ten cores. The pre-change profile was 58.8%
`fft_real`, 30.7% mel projection, 6.8% allocator; after the change the front end is ~0.03% of
audio-dependent work and no longer worth optimizing.

### Where transcription time goes

Phase split, measured by differencing a `--max-tokens 1` run against a full run:

| audio | prefill | decode |
|---|---:|---:|
| 19.1 s | 78% | 22% |
| 57.2 s | 79% | 21% |

Sampling profile of a full run: `vec_dot_q8_0_2rows_i8mm_prequant` 112,477 samples (~61%), idle
spin ~38%, audio encoder `erff` 415 (0.2%). The front end and the ASR encoder are both negligible;
the cost is language-model matmul.

### Prefill scales quadratically with audio duration

Qwen3-ASR emits ~13.05 audio embedding tokens per second of audio.

| audio | tokens | prefill | ms/token |
|---|---:|---:|---:|
| 19.1 s | 249 | 6.77 s | 27.2 |
| 57.2 s | 746 | 23.00 s | 30.8 |
| 183.4 s | 2393 | 102.40 s | 42.8 |

These fit `cost_per_token ~= 25.3 + 0.0073 * n` ms (consecutive slopes 0.00734 and 0.00727), so
total prefill is O(n^2). The constant term is weight streaming; the linear term is attention over
the KV cache. They cross near 3,470 tokens, about 4.4 minutes of audio: shorter files are
matmul-bound, longer files are attention-bound. A separately measured 33.9-minute recording
(26,468 tokens, 2004 s) is consistent with the quadratic term dominating at length.

### Batched prefill depends on the weight quantization

Interleaved on/off runs, ~480-token prompt, `--max-tokens 1`:

| model | min | median |
|---|---:|---:|
| Qwen3-ASR-1.7B-Q8_0 | 1.10x | 1.15x |
| Qwen3.5-2B-Q4_K_M | 1.50x | 1.46x |

Q8_0 appears in neither `batch_fast_supported` (Q2_K..Q6_K) nor `batch_exact_supported`
(Q4_0/Q4_1/Q5_0/Q5_1/K-quants/IQ4_NL), so `bmm_prefill` falls through to its per-token loop and only
cache locality remains. A K-quant build of the same model is the cheapest way to get the larger
win; a batched Q8_0 kernel is the open work item.

Qwen3Next/Qwen3.5 dense prefill also batches the independent QKV, gate, and output projections
around each SSM layer. The convolution and Gated DeltaNet state transition still execute in token
order, preserving causality and the sequential state update. A synthetic fused/split-gate
regression test is bit-identical to the prior per-token path with F32 weights. No timing claim is
recorded yet for this change.

### Multimodal encoder matrices and attention

Vision and Qwen3-ASR sidecar encoders batch F16/BF16 matrix projections across their token axis.
The F16 kernel expands each stored weight row once for an Accelerate SGEMM; the BF16 kernel consumes
the stored rows directly across packed activation pairs. Other storage types keep their existing
per-token path. Both the batched path and its
per-token fallback narrow F32 activations to the F16/BF16 dot type selected by GGML for the stored
matrix. The batch conversion is retained in reusable scratch across weight-row evaluation. On
AArch64 hosts with `FEAT_BF16` (including Apple M5), runtime dispatch uses native 2-token x 2-row
`BFMMLA` tiles, with `BFDOT` handling odd rows/tokens and the portable NEON widening/F32 FMA
implementation retained as the fallback. Set
`GGUF_AARCH64_BF16=0` to force that fallback for comparison or rollback. x86_64 keeps its AVX2
widening/FMA path.

Full self-attention in Qwen3-VL/Qwen3.5, Gemma3, Idefics3, and Qwen3-ASR encoders shares a blocked
implementation. On macOS, each 128-query block uses Accelerate SGEMM for `Q*K^T` and `P*V`, with
vForce exponentiation between them; the bounded block avoids allocating a full score matrix for
every head. Other hosts retain the online-softmax SIMD-dot fallback. Image microbatches pass an
explicit sequence count, so attention never crosses from one image into another.

Qwen3-VL/Qwen3.5 vision M-RoPE now computes its frequency/trigonometric table once per patch grid
instead of once per vision layer. The cached table is reused by every compatible image and applied
across token rows in parallel; a scalar-reference regression test is bit-identical.

`--image-batch` additionally groups up to four same-shape Qwen3-VL/Qwen3.5 images into these token
batches. Vision RoPE and attention remain isolated per image, and a 4096-patch-token bound splits
large inputs before allocating encoder activations. Text prefill and decoding remain independent.

An alternating width-1/width-4 check on `mac-m5-local` (2026-08-30) used the
`Qwen3.5-2B-Q4_K_M` model with its F16 sidecar, four non-deduplicated path aliases for the same
512x384 prepared crop, `--max-tokens 1 --think no --seed 1`, and a warm local release build. The
one-token budget intentionally isolates media processing; it is not an output-quality setting.

| encoder chunk width | total seconds, four trials | median total | mean seconds/image |
|---:|---|---:|---:|
| 1 | 36.193, 46.602, 44.406, 53.550 | 45.504 | 11.297 |
| 4 | 37.390, 42.425, 48.309, 67.842 | 45.367 | 12.248 |

Within this F16 width-1/width-4 comparison, all records completed with identical status/text output.
The medians are effectively equal
(-0.3% for width 4), while width 4 is 8.4% slower by mean and shows more variance. A fixed-eight-
thread pair likewise did not show a gain. The honest result for this workload is therefore no
demonstrated cross-record throughput improvement: a single 768-patch image already supplies a large
matrix batch, and independent text prefill/decode remains. Treat the microbatch as a bounded
execution path, not a speed claim, until a quieter multi-workload benchmark establishes otherwise.

The Apple M5 enablement was checked with a 4096-element synthetic BF16 dot using already-packed
activations: native `BFDOT` was about 4.1x faster than widening to F32 before FMA. Treat this as a
kernel-level sanity check rather than an end-to-end model claim; sidecar shape, token count,
threading, thermal state, and background load determine the realized encoder speedup.

That historical probe predates both the blocked Accelerate attention path and the `BFMMLA` matrix
tile. No end-to-end timing claim is recorded for those changes until they can be benchmarked under
controlled load.

### Threads

30 s audio, warm cache:

| threads | real | user |
|---|---:|---:|
| 4 | 17.59 s | 61.97 s |
| 6 | 16.42 s | 78.48 s |
| 8 | 15.64 s | 92.83 s |
| 10 | 15.65 s | 103.15 s |

`--threads 8` matches the default on wall clock while using ~11% less CPU.

### Operational notes

- The KV cache is sized from the model's `seq_len`, not the prompt, and is allocated per generation
  call. For this model at the default 65,536 context that is roughly 1.9 GB per call, re-done for
  every `--audio-batch` record. `--context-size` caps it; a 30-second segment needs about 610
  tokens.
- Measurements on a thermally saturated machine are unusable: an identical batch command measured
  105.5 s and then 78.2 s (+/-30%). Interleave the variants being compared, take min-of-N, and let
  the machine cool between long runs.
- Highly repetitive synthetic speech is a poor benchmark input: it trips the repetition guards and
  truncates transcripts, which silently changes how much decode work a run does.

## Benchmark Caveats

- Results come from different dates, machines, and code revisions.
- Some runs include profiling or debug behavior that affects runtime.

## Legacy README Snapshots

### Llama 3 8B prompt run progression

Prompt: `Tell me in 1 line what is Microsoft.`

| Variant | Reported wall time |
|---|---:|
| C version (`llama3pure`) | 2:41.17 |
| Rust (early baseline) | 4:48.39 |
| Rust + SIMD | 2:02.36 |
| Rust + Rayon | 15.553s |
| Rust + Rayon + `RUSTFLAGS="-C target-cpu=native"` | 14.758s |

### Legacy comparison: `llama-cli` vs `llama3pure`

Same Qwen3-Coder-Next prompt workload (`/usr/bin/time -l`):

| Tool | real | user | sys | max RSS |
|---|---:|---:|---:|---:|
| `llama-cli` | 840.84s | 723.82s | 271.35s | 23,993,057,280 |
| `llama3pure` | 402.09s | 1471.08s | 615.37s | 24,622,071,808 |

## `test.md` Optimization Timeline (2026-02-10)

Workload used repeatedly:

```bash
/usr/bin/time -l ./target/release/llama3pure -model Qwen3-Coder-Next-Q4_K_M.gguf \
  -prompt "Can you write me a programm in Rust that can convert PNG images to JPEG" \
  -max_tokens 50000 -context_size 250000
```

| Label in notes | real | user | sys | max RSS |
|---|---:|---:|---:|---:|
| Baseline reference | 402.09s | 1471.08s | 615.37s | 24,622,071,808 |
| `updates (2026-02-10)` | 329.40s | 863.52s | 503.91s | 17,901,813,760 |
| `deep optimization pass` | 327.78s | 884.33s | 499.50s | 15,154,610,176 |
| `arm kernels + profiling` | 505.45s | 1881.64s | 565.64s | 14,985,953,280 |
| `full run after matmul 1/2/3` | 427.90s | 1384.12s | 639.31s | 14,742,552,576 |

Notes:
- The profiling-enabled run is expected to be slower.
- Memory footprint trends downward across most optimization passes.

## Reproducibility Guidance

From the original notes:
- keep model, prompt, `max_tokens`, and `context_size` fixed
- use deterministic decoding for comparisons:
  - `-temperature 0 -top_k 1 -top_p 1`
- compare both wall time and token throughput

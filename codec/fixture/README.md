# Qwen3-TTS ICL graph checks on a speech fixture

The [first report](https://github.com/vllm-project/vllm-omni/pull/12403#issuecomment-8054019499) and [follow-up](https://github.com/vllm-project/vllm-omni/pull/12404#issuecomment-8054029075) describe an RTX 6000 Ada. This run used one H20. The unmodified H20 backend produced identical waveforms on the old and new revisions. A separate, deliberately forced cuBLASLt experiment reproduced a sensitivity to BF16 matrix dimensions. It cannot establish which kernels ran on Ada. Please repeat the native comparison on Ada.

| Label | Revision | Reference |
|---|---|---|
| base | 6fd7deb8d38fce000fb3dd38c1ebbacdde60dd21 | full decoder |
| icl | 22f9551bcd8ce12122090cfcc7ccb7f8bfda9486 | base |
| tail | 55c33e6f68e707d58a3cff71c7f96331566f9fd3 | icl |
| fixed | 2b186e360391e2917e6225cc1360dbfcf65b2846 | base |
| fixedtail | 7fb2bedc8a08c2274a6338b85e7fffd5d190734c | fixed |

## Reproduction

From a vllm-omni checkout with the revisions and evidence branch fetched, use the [pinned tokenizer](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/fd4b254389122332181a7c3db7f27e918eec64e3/speech_tokenizer). The launcher extracts the decoder modules and skips package initialization. It prints a temporary output directory for the waveforms and logs. No recording, codec IDs or reconstructed speech are included here.

```bash
export TOKENIZER=/path/to/speech_tokenizer
bash codec/fixture/run.sh
# For all three timing rounds and the optional diagnostic, use this instead.
CUDA_HOME=/path/to/cuda-13 REPEAT=1 STRESS=1 bash codec/fixture/run.sh
```

The H20 had driver 535.161.08 with CUDA 13.0 forward compatibility. Native checks used PyTorch 2.14.0+cu130 with Triton 3.8.0 and a second environment with 2.13.0+cu130 and Triton 3.7.1. Both used Transformers 5.14.0, vLLM 0.30.0 and BF16 time-major decoding. In a scratch copy of Transformers, the eager mask's zero scalar is allocated with torch.zeros on device to avoid a host copy during CUDA graph capture. All arms used the same workaround. We enabled Triton autotuning cache reuse. Timing and forced-algorithm checks here use 2.14.

## Native comparison

The 24 kHz mono asset tests/assets/qwen3_tts/clone_2.wav yields 101 frames. The encoder ran separately in FP32 and BF16 since the report omitted its dtype. The first batch at B1 with 4 then 4 frames uses zero-based frame 78 as the only reference, followed by 79–82 and 83–86. Only that recording and cut were specified. The rest uses deterministic slices of this same recording. Each attention and encoding combination has eight batches per shape, 48 batches and 208 rows per chunk. These are repeated slices with 190 distinct (reference length, start, n, m) tuples. This differs from the reported three recordings and 123 distinct sequences. The SDPA grid also includes the full eager grid. Reference lengths are 1, 7, 12, 13, 36, 44, 69, 71 and 72, left padded to 72.

[Native results](native.log) list PyTorch version, candidate, check, attention-encoder-B-n-m, chunk, batches above threshold, differing rows, max absolute error, max relative L2, cache equality across both steps, and the two errors on batch zero. Each step compares the returned samples as FP32 before PCM16 conversion. A batch fails if max absolute error exceeds 0.002 or relative L2 exceeds 0.01. The cache check hashes reference hidden and convolution states, prefix hidden, suffix quantized and convolution states and per-layer KV after each chunk. All errors were zero. [Byte checks](bytes.log) add a direct base to fixedtail comparison. Columns after encoder dtype count rows in fully identical batches for each chunk, matching cache fingerprints for each chunk, total rows per chunk, then total samples across both chunks. Every line matched 208/208 rows and 48/48 cache fingerprints per chunk.

## Controlled diagnostic

The diagnostic reuses batch zero with FP32 encoding and eager attention. It calls the time-major stack directly on hidden states from the corresponding decoder. Before perturbing algorithm selection it checks the reference against the native graph. In each pair we apply the same algorithm selection rule to both paths. The helper searches for a cuBLASLt split-K configuration with two partitions that passes AlgoCheck and fits the given workspace budget. If none qualifies it uses the first heuristic result. Shapes can change the selected reduction. Timing runs use the native backend exclusively.

- [Original ICL](stress-icl.log) and [fixed ICL](stress-fixed.log) compare full first-chunk decoding with the ICL optimization. Six shapes × eight scopes × three budgets give 144 comparisons per revision. Scopes include both pwconv1 projections, all transposed convolutions, their union and five individual transpose weight shapes. Budgets are 1024, 256 and 4096 KiB. The named four-frame cut at 1024 KiB reached 0.00952148 with only pwconv1 under the test policy and 0.009765625 with only the transposed convolutions under that policy. Originally 50/144 exceeded a threshold, with max absolute error 0.02380371 and max relative L2 1.136%. The fix yielded 0/144 and zero error.
- [Original tail](stress-tail.log) and [fixed tail](stress-fixedtail.log) compare the same stack with per-block trimming disabled and enabled, using the corresponding parent ICL behavior on chunk one. Six shapes × two chunks × four scopes × three budgets give 144 comparisons per revision. The scopes cover the last three transposes individually and together. Budgets are 1024, 4096 and 16384 KiB. Originally 16/72 first chunks and 12/72 second chunks exceeded a threshold. Max absolute errors were 0.0078125 and 0.00939941. Both fell to zero with the fix.

Each comparison gives B, first chunk size, chunk number for the tail diagnostic, scope, negative budget in KiB and the absolute and relative errors. The last pair after baseline-v-native describes the effect of the alternate backend on the reference itself. It is excluded from the optimization error. Counts describe sensitivity tests and do not estimate a production error rate.

## Native timing

[Raw CUDA events](timing.log) cover isolated segmented graph replay with eager attention. Each case uses batch zero from FP32 encoding, six warmups and nine blocks of 16 replays. Each line records round, ms, arm, B, n, m, chunk, median ms per replay, and all nine group means. We take the median of the three process medians. The first set was collected during diagnosis, in order base, icl, fixed, tail, fixedtail. The next sets ran in reverse and forward order of the revision table. The two timing-only rounds also report peak allocated and reserved bytes at the end of the grid. The final tail source differs from the first run only by formatting. These are decoder measurements. They exclude graph capture, transfers, scheduling, synthesis from text and playback.

### H20 replay medians

Times in ms. The last three columns give latency reductions for the fixed arms. A negative reduction indicates a slower replay.

| B | Frames | Chunk | Base | ICL (old) | Tail (old) | ICL (fixed) | Tail (fixed) | ICL vs base | Tail vs fixed ICL | Tail vs base |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1→2 | 1 | 5.865 | 3.105 | 2.760 | 3.488 | 3.192 | 40.5% | 8.5% | 45.6% |
| 1 | 1→2 | 2 | 2.340 | 2.348 | 1.952 | 2.348 | 2.011 | -0.3% | 14.4% | 14.1% |
| 1 | 4→4 | 1 | 6.014 | 3.341 | 2.896 | 3.701 | 3.311 | 38.5% | 10.5% | 44.9% |
| 1 | 4→4 | 2 | 2.413 | 2.414 | 1.967 | 2.410 | 2.027 | 0.1% | 15.9% | 16.0% |
| 4 | 1→2 | 1 | 16.542 | 5.302 | 3.456 | 6.761 | 5.074 | 59.1% | 24.9% | 69.3% |
| 4 | 1→2 | 2 | 4.401 | 4.398 | 2.466 | 4.391 | 2.661 | 0.2% | 39.4% | 39.5% |
| 4 | 4→4 | 1 | 17.138 | 5.983 | 4.149 | 7.463 | 5.785 | 56.5% | 22.5% | 66.2% |
| 4 | 4→4 | 2 | 4.755 | 4.775 | 2.959 | 4.776 | 3.150 | -0.5% | 34.0% | 33.7% |
| 8 | 1→2 | 1 | 30.579 | 8.382 | 4.496 | 11.284 | 7.702 | 63.1% | 31.7% | 74.8% |
| 8 | 1→2 | 2 | 7.169 | 7.200 | 3.341 | 7.201 | 3.692 | -0.4% | 48.7% | 48.5% |
| 8 | 4→4 | 1 | 31.757 | 9.631 | 5.807 | 12.531 | 8.989 | 60.5% | 28.3% | 71.7% |
| 8 | 4→4 | 2 | 7.781 | 7.819 | 3.992 | 7.813 | 4.341 | -0.4% | 44.4% | 44.2% |

Across all shapes and arms the largest range of the three process medians was 0.082 ms. In both timing-only rounds the peak allocated / reserved MiB across the grid were 1395 / 3578 for base, 661 / 1250 for icl, 516 / 688 for tail, 1139 / 2946 for fixed and 1061 / 2944 for fixedtail. Preserving dense matrix shapes costs both time and memory versus the earlier optimization.

OpenAI Codex assisted with the scripts, measurements and write-up.

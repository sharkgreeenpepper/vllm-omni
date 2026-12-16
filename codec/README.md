# Qwen3-TTS segmented decoder microbenchmark

Synthetic codec inputs, no text, speaker recording or other user data. The generated WAVs are decoder test signals and may sound like noise. Each WAV is row zero at 24 kHz mono, and each NumPy file contains all rows as float32. The first chunk has 1,920 samples and the second has 3,840. No listening, speech quality or serving claim.

| Arm | vLLM-Omni revision |
|---|---|
| base | da387adca08cf70ec1422bbae23d8f625d59d50b |
| icl | 0587865b47f482bc9c6b2f47bb22d27f6c56d8f8 |
| tail (includes icl) | a68ab5806b5cbda36a4a593746f1e14dc8167b99 |

One NVIDIA H20. PyTorch 2.13.0, CUDA 13.0 with forward compatibility, Triton 3.7.1, Transformers 5.14.0, vLLM 0.30.0. Only the decoder modules and their direct dependencies are extracted from each commit. Package initialization is skipped. This does not run the server or the fused single-stage decoder.

Use the public Qwen/Qwen3-TTS-12Hz-1.7B-Base speech_tokenizer weights. In a checkout with all three commits, run the following with a local snapshot path.

```bash
TOKENIZER=/path/to/speech_tokenizer bash /path/to/reproduce.sh
```

SDPA, BF16, time-major convolutions, segmented ICL CUDA Graphs. Fixed codec seed 22 + batch size, 16 codebooks. Compare padded prefixes (7/36/72/13) and full 72-frame references, then time the full-reference case. The ramp starts with 1 and 2 frames. First and second graph replay are measured separately by CUDA events. Each process uses 10 warmups and five groups of 40 replays per shape. Each ms record gives the median group mean followed by all group means. No queueing, graph capture or host transfers in the timing.

The .log files are the forward run, .rev the reverse run and .final a fresh run with output export and peak process allocator counters in bytes. First two rounds preceded comment-only cleanup in model code. Compare the same batches across arms. The check fields are maximum absolute PCM difference, relative L2 difference and exact cache equality. Thresholds are 0.002, 0.01 and true. extra.tail covers eager continuation versus base for ICL and x-vector, seed 77, including rolling past the window. The script writes reference tensors to its temporary directory. Output paths and formatting have been adapted for standalone replay.

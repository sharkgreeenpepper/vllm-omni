# Qwen3-TTS segmented decoder microbenchmark

See the [speech fixture checks](fixture/README.md) for the BF16 investigation, old and fixed revisions, and six-shape replay measurements. In that subdirectory, fixed and fixedtail refer to the two candidates called icl and tail here.

The separate synthetic suite below uses random codec inputs, no text, speaker recording or other user data. The generated WAVs are decoder test signals and may sound like noise. Each WAV is row zero at 24 kHz mono, and each NumPy file contains all rows as float32. The measured graph chunks have 1,920 and 3,840 samples. Each eager file name ends in the frame count, with 1,920 samples per frame. No listening, speech quality or serving claim.

| Arm | vLLM-Omni revision |
|---|---|
| base | 6fd7deb8d38fce000fb3dd38c1ebbacdde60dd21 |
| icl | 2b186e360391e2917e6225cc1360dbfcf65b2846 |
| tail (includes icl) | 7fb2bedc8a08c2274a6338b85e7fffd5d190734c |

One NVIDIA H20, driver 535.161.08. PyTorch 2.13.0, CUDA 13.0 with forward compatibility, Triton 3.7.1 with autotuning cache reuse, Transformers 5.14.0, vLLM 0.30.0. Only the decoder modules and their direct dependencies are extracted from each commit. Package initialization is skipped. The same temporary Transformers mask edit as in the speech fixture environment was present. The synthetic graph uses SDPA. This does not run the server or the fused single-stage decoder.

The speech_tokenizer weights and config match [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/fd4b254389122332181a7c3db7f27e918eec64e3/speech_tokenizer) byte for byte. In a checkout with all three commits, run the following with a local snapshot path.

```bash
TOKENIZER=/path/to/speech_tokenizer bash /path/to/reproduce.sh
```

SDPA, BF16, time-major convolutions, segmented ICL CUDA Graphs. Fixed codec seed 22 + batch size, 16 codebooks. Compare padded prefixes (7/36/72/13) and full 72-frame references, then time the full-reference case. The ramp starts with 1 and 2 frames. First and second graph replay are measured separately by CUDA events. Each process uses 10 warmups and five groups of 40 replays per shape. Each ms record gives the median group mean followed by all group means. No queueing, graph capture or host transfers in the timing.

Each graph arm ran in three separate processes. The .log round ran base, icl, tail. The .rev round reversed the order and .final repeated the first order. Report the median of the three process medians. Each log includes peak allocated and reserved bytes. The archived graph files come from the final round. The check columns give maximum absolute PCM difference, relative L2 difference and exact cache equality. Thresholds are 0.002, 0.01 and true. Reproduce one forward round and the eager checks with the command above.

For eager continuation, extra.py starts with one frame, then calls decode_suffix for 2, 4, 8, 16, 25, 25 and 3 frames. It uses seed 77, ICL (72 reference frames) or x-vector (no reference), and batches 1 and 4. The two suffix caches are compared in memory against the saved base values. The 28 rows in extra.tail map to matching file names in base/ and tail/. The command below checks the archived PCM pairs without a GPU. Cache comparisons require rerunning the decoder.

```bash
cd codec
python3 - <<'PYTHON'
from pathlib import Path
for mode in ("icl", "xvec"):
    for batch in (1, 4):
        for i, frames in enumerate((2, 4, 8, 16, 25, 25, 3)):
            for ext in ("npy", "wav"):
                name = f"{mode}-{batch}-{i}-{frames}.{ext}"
                assert Path("base", name).read_bytes() == Path("tail", name).read_bytes(), name
print("28 matched eager outputs in both formats")
PYTHON
```

OpenAI Codex assisted with the scripts, measurements and write-up.

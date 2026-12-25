"""Compare raw contiguous fp32 bytes, plus the two cache fingerprints."""

import sys
from pathlib import Path

import torch

root = Path(sys.argv[1])
for ref, tag in [
    ("base", "icl"),
    ("icl", "tail"),
    ("base", "fixed"),
    ("fixed", "fixedtail"),
    ("base", "fixedtail"),
]:
    for attn in ["eager", "sdpa"]:
        for typ in ["fp32", "bf16"]:
            exact = [0, 0]
            caches = [0, 0]
            rows = samples = 0
            for batch in [1, 4, 8]:
                for n, m in [(1, 2), (4, 4)]:

                    def records(label):
                        return torch.load(
                            root / f"{label}-{attn}-{typ}-{batch}-{n}-{m}.pt",
                            map_location="cpu",
                            weights_only=True,
                        )

                    x, y = records(ref), records(tag)
                    assert len(x) == len(y) == 8
                    for w, z in zip(x, y):
                        for i in (0, 1):
                            if w[i].contiguous().numpy().tobytes() == z[i].contiguous().numpy().tobytes():
                                exact[i] += batch
                            caches[i] += int(w[2 + i] == z[2 + i])
                            samples += w[i].numel()
                        rows += batch
            print(
                torch.__version__.split("+")[0].rsplit(".", 1)[0],
                ref,
                tag,
                attn,
                typ,
                *exact,
                *caches,
                rows,
                samples,
            )

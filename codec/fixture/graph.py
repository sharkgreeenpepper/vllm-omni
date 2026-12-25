import hashlib
import statistics
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from vllm_omni.model_executor.models.qwen3_tts.segmented_graph_wrapper import (
    CUDAGraphDecoderWrapper,
)
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Config,
)
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Decoder,
)


def load_decoder(model, mode):
    cfg = Qwen3TTSTokenizerV2Config.from_pretrained(model).decoder_config
    with torch.device("cuda"):
        dec = (
            Qwen3TTSTokenizerV2Decoder._from_config(cfg, attn_implementation=mode)
            .to(dtype=torch.bfloat16)
            .eval()
        )
    with safe_open(Path(model) / "model.safetensors", framework="pt", device="cpu") as f:
        dec.load_state_dict({k[8:]: f.get_tensor(k) for k in f.keys() if k.startswith("decoder.")})
    dec.enable_time_major_conv()
    print(
        "decoder",
        sys.modules[dec.__module__].__file__,
        torch.cuda.get_device_name(),
        cfg._attn_implementation,
        dec.config._attn_implementation,
    )
    assert dec.config._attn_implementation == mode
    return dec


def capture(d, b, n, m):
    w = CUDAGraphDecoderWrapper(d, num_quantizers=16, capture_batch_sizes=[1, 4, 8], codec_chunk_ramp=[n, m])
    dev = torch.device("cuda")
    w._capture_icl_prefix(b, dev, torch.long)
    first = w.icl_prefix_states[b]
    w._capture_combined_suffix("icl", b, n + m, first["cache"], dev, torch.long)
    return first, w.combined_states[("icl", b, n + m)]


def rows(b, n, m, j, ids):
    lens = (1, 7, 12, 13, 36, 44, 69, 71, 72)
    for i in range(b):
        k = j * b + i
        ref = lens[k % len(lens)]
        start = 78 if k == 0 else (13 * k + 5 * j + 3 * n) % (ids.shape[-1] - ref - n - m + 1)
        yield ref, ids[:, start : start + ref + n + m]


def fill(first, second, b, n, m, j, ids):
    a = first["input"]
    s = second["input"]
    a["codes"].zero_()
    for x in [a["hidden_mask"], a["prefix_attention_mask"], a["suffix_attention_mask"], s["mask"]]:
        x.fill_(1)
    for i, (p, z) in enumerate(rows(b, n, m, j, ids)):
        a["codes"][i, :, 72 - p :] = z[:, : p + n]
        s["codes"][i] = z[:, p + n :]
        a["hidden_mask"][i, :, : 72 - p] = 0
        for x in [a["prefix_attention_mask"], a["suffix_attention_mask"], s["mask"]]:
            x[i, : 72 - p] = 0
    first["graph"].replay()
    c = first["cache"]
    s["quantized"].copy_(c["suffix_quantized"])
    s["conv"].copy_(c["suffix_conv"])
    second["graph"].replay()


def cache(c, suffix=None):
    out = [c[k] for k in ("ref_hidden", "ref_conv", "prefix_hidden")]
    out.extend(suffix if suffix is not None else [c["suffix_quantized"], c["suffix_conv"]])
    out.extend(x for layer in c["past_key_values"].layers for x in (layer.keys, layer.values))
    xx = torch.cat([x.reshape(-1) for x in out])
    return hashlib.sha256(xx.view(torch.uint8).cpu().numpy()).hexdigest()


def timeit(g):
    for _ in range(6):
        g.replay()
    ms = []
    for _ in range(9):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(16):
            g.replay()
        b.record()
        b.synchronize()
        ms.append(a.elapsed_time(b) / 16)
    return ms


def run(model, root, arm, mode, baseline, kind):
    d = load_decoder(model, mode)
    root = Path(root)
    names = ["fp32", "bf16"]
    ids = {k: torch.load(root / (k + ".pt"), map_location="cuda", weights_only=True) for k in names}
    for b, n, m in [(1, 4, 4), (1, 1, 2), (4, 1, 2), (4, 4, 4), (8, 1, 2), (8, 4, 4)]:
        if kind == "small" and b != 1:
            continue
        first, second = capture(d, b, n, m)
        for name in names:
            key = f"{mode}-{name}-{b}-{n}-{m}"

            def loc(tag):
                return root / (tag + "-" + key + ".pt")

            if kind != "time":
                records = []
                for j in range(8):
                    fill(first, second, b, n, m, j, ids[name])
                    c = first["cache"]
                    x = first["output"][..., -1920 * n :].float().cpu()
                    y, q, v = second["output"]
                    y = y.float().cpu()
                    assert (
                        x.shape == (b, 1, n * 1920)
                        and y.shape == (b, 1, m * 1920)
                        and torch.isfinite(x).all()
                        and torch.isfinite(y).all()
                    )
                    records.append((x, y, cache(c), cache(c, [q, v])))
                torch.save(records, loc(arm))
                if baseline != "-":
                    ref = torch.load(loc(baseline), weights_only=True)
                    same = all(a[2:] == z[2:] for a, z in zip(ref, records))
                    for idx in (0, 1):
                        src = torch.stack([r[idx] for r in ref])
                        cur = torch.stack([r[idx] for r in records])
                        err = (src - cur).flatten(1)
                        mx = err.abs().amax(1)
                        rel = err.norm(dim=1) / src.flatten(1).norm(dim=1).clamp_min(1e-12)
                        print(
                            "check",
                            key,
                            idx + 1,
                            int(((mx > 0.002) | (rel > 0.01)).sum()),
                            int((err.reshape(8 * b, -1).abs().amax(1) != 0).sum()),
                            round(mx.max().item(), 8),
                            round(rel.max().item(), 8),
                            same,
                            round(mx[0].item(), 8),
                            round(rel[0].item(), 8),
                        )
        if mode == "eager" and kind in ("time", "all"):
            fill(first, second, b, n, m, 0, ids["fp32"])
            for idx, graph in enumerate([first["graph"], second["graph"]]):
                ms = timeit(graph)
                print("ms", arm, b, n, m, idx + 1, statistics.median(ms), ms)
        print("done", arm, mode, b, n, m, torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
        run.live_graphs = first, second


if __name__ == "__main__":
    with torch.inference_mode():
        model, root, arm, modes, baseline, kind = sys.argv[1:]
        for mode in modes.split(","):
            run(model, root, arm, mode, baseline, kind)

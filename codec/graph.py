import sys
import statistics
from pathlib import Path
import torch
from safetensors import safe_open
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Config,
)
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Decoder,
)
from vllm_omni.model_executor.models.qwen3_tts.segmented_graph_wrapper import (
    CUDAGraphDecoderWrapper,
)

model = Path(sys.argv[1])
arm = sys.argv[2]
config = Qwen3TTSTokenizerV2Config.from_pretrained(model).decoder_config
with torch.device("cuda"):
    d = Qwen3TTSTokenizerV2Decoder._from_config(config).to(dtype=torch.bfloat16).eval()
with safe_open(model / "model.safetensors", framework="pt", device="cpu") as f:
    d.load_state_dict(
        {k[8:]: f.get_tensor(k) for k in f.keys() if k.startswith("decoder.")}
    )
d.enable_time_major_conv()
print(
    arm,
    sys.modules[d.__module__].__file__,
    torch.cuda.get_device_name(),
    config._attn_implementation,
)


def compare(key, data):
    file = Path(sys.argv[3]).parent / (key + ".pt")
    data = [x.cpu() for x in data]
    if key.startswith(("first-", "second-")):
        import numpy as np
        import wave

        out = Path(sys.argv[3]) / arm
        out.mkdir(parents=True, exist_ok=True)
        pcm = data[0].float().numpy()
        np.save(out / (key + ".npy"), pcm)
        with wave.open(str(out / (key + ".wav")), "wb") as w:
            w.setparams((1, 2, 24000, 0, "NONE", "NONE"))
            w.writeframes((pcm[0].clip(-1, 1) * 32767).astype("<i2").tobytes())
    if arm == "base":
        torch.save(data, file)
    else:
        orig = torch.load(file, weights_only=True)
        err = orig[0].float() - data[0].float()
        mx = err.abs().max().item()
        rel = (err.norm() / orig[0].float().norm().clamp_min(1e-12)).item()
        exact = all(torch.equal(x, y) for x, y in zip(orig[1:], data[1:], strict=True))
        print("check", key, mx, rel, exact)
        assert mx <= 0.002 and rel <= 0.01 and exact


def cache(c):
    return [
        c[k]
        for k in [
            "ref_hidden",
            "ref_conv",
            "prefix_hidden",
            "suffix_quantized",
            "suffix_conv",
        ]
    ] + [x for layer in c["past_key_values"].layers for x in (layer.keys, layer.values)]


def measure(g):
    for _ in range(10):
        g.replay()
    times = []
    for j in range(5):
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        for _ in range(40):
            g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) / 40)
    return times


with torch.inference_mode():
    for batch in (1, 2, 4):
        torch.manual_seed(22 + batch)
        w = CUDAGraphDecoderWrapper(
            d,
            num_quantizers=16,
            capture_batch_sizes=[1, 2, 4],
            codec_chunk_ramp=[1, 2, 4, 8, 16, 25],
        )
        w._capture_icl_prefix(batch, torch.device("cuda"), torch.long)
        first = w.icl_prefix_states[batch]
        w._capture_combined_suffix(
            "icl", batch, 3, first["cache"], torch.device("cuda"), torch.long
        )
        second = w.combined_states[("icl", batch, 3)]
        for case in ("padded", "full"):
            inp = first["input"]
            inp["codes"].random_(0, 2048)
            for key in (
                "hidden_mask",
                "prefix_attention_mask",
                "suffix_attention_mask",
            ):
                inp[key].fill_(1)
            if case == "padded":
                for i in range(batch):
                    pad = 72 - [7, 36, 72, 13][i]
                    inp["codes"][i, :, :pad] = 0
                    inp["hidden_mask"][i, :, :pad] = 0
                    inp["prefix_attention_mask"][i, :pad] = 0
                    inp["suffix_attention_mask"][i, :pad] = 0
            first["graph"].replay()
            c = first["cache"]
            compare(f"first-{batch}-{case}", [first["output"][..., -1920:]] + cache(c))
            if case == "full":
                second["input"]["codes"].random_(0, 2048)
                second["input"]["quantized"].copy_(c["suffix_quantized"])
                second["input"]["conv"].copy_(c["suffix_conv"])
                second["graph"].replay()
                compare(f"second-{batch}", list(second["output"]))
        for label, stage in [("first", first), ("second", second)]:
            times = measure(stage["graph"])
            print("ms", arm, batch, label, statistics.median(times), times)
    print(
        "peak_bytes",
        torch.cuda.max_memory_allocated(),
        torch.cuda.max_memory_reserved(),
    )

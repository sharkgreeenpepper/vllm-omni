import sys
from pathlib import Path

import soundfile
import torch
from safetensors import safe_open
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Config,
)
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Encoder,
)

model = Path(sys.argv[1])
config = Qwen3TTSTokenizerV2Config.from_pretrained(model)
x, sr = soundfile.read(sys.argv[2], dtype="float32")
assert sr == 24000 and x.ndim == 1
audio = torch.from_numpy(x)[None, None].cuda()
with torch.inference_mode():
    with torch.device("cuda"):
        enc = Qwen3TTSTokenizerV2Encoder._from_config(config.encoder_config).eval()
    with safe_open(model / "model.safetensors", framework="pt", device="cpu") as f:
        state = {k[8:]: f.get_tensor(k) for k in f.keys() if k.startswith("encoder.")}
        r = enc.load_state_dict(state, strict=False)
        print("load", str(r)[:400], config.encoder_valid_num_quantizers)
        assert not r.missing_keys
    for name, dtype in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        enc.to(dtype=dtype)
        ids = enc.encode(audio.to(dtype), return_dict=True).audio_codes[0, :16, :].contiguous().cpu().long()
        print(name, ids.shape, ids.min(), ids.max())
        torch.save(ids, sys.argv[3] + "/" + name + ".pt")

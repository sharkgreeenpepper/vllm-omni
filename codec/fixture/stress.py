"""Diagnostic only. Run in a separate process from native replay and timing."""

import ctypes as ct
import sys
from pathlib import Path

import torch
import vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.time_major_stack as stacklib
from torch.nn.functional import linear

from graph import load_decoder, rows


def diff(x, y):
    return (int((x != y).sum()), float((x.float() - y.float()).abs().amax()))


def inputs(d, ids, b, n, m, continuation, j=0):
    x = torch.zeros((b, 16, 72 + n), device="cuda", dtype=torch.long)
    mask = torch.ones(b, 72 + n, dtype=torch.bool, device="cuda")
    for i, (p, z) in enumerate(rows(b, n, m, j, ids)):
        x[i, :, 72 - p :] = z[:, : p + n]
        mask[i, : 72 - p] = 0
    s = d._time_major_stack
    captured = []

    def save(h, **kwargs):
        captured.append(h)
        return h

    d._time_major_stack = save
    c = {}
    d._decode_icl_first_chunk(
        x,
        c,
        72,
        prefix_hidden_mask=mask[:, None].bfloat16(),
        prefix_attention_mask=mask[:, :72],
        suffix_attention_mask=mask,
    )
    if not continuation:
        d._time_major_stack = s
        return captured
    new = torch.stack([z[:, p + n :] for p, z in rows(b, n, m, j, ids)])
    d._decode_suffix(
        new,
        c["suffix_quantized"],
        c["suffix_conv"],
        c,
        72,
        m,
        False,
        attention_mask=torch.nn.functional.pad(mask, (0, m), value=True),
    )
    d._time_major_stack = s
    assert len(captured) == 2
    return captured


def run():
    tag, model, root = sys.argv[1:]
    root = Path(root)
    continuation = tag in ("tail", "fixedtail")
    algo = ct.CDLL(str(root / "split2.so")).inspect_gemm
    algo.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 5 + [ct.POINTER(ct.c_int)]
    algo.restype = ct.c_int
    workspace = torch.empty(32 << 20, dtype=torch.uint8, device="cuda")
    d = load_decoder(model, "eager")
    ids = torch.load(root / "fp32.pt", weights_only=True, map_location="cuda")
    stack = d._time_major_stack

    def calc(x, w, bias=None, transpose=0):
        m = x.numel() // x.shape[-1]
        k = x.shape[-1]
        n = w.numel() // k
        assert x.is_contiguous() and w.is_contiguous() and w.shape == ((n, k) if transpose else (k, n))
        y = x.new_empty((*x.shape[:-1], n))
        results = (ct.c_int * 72)()
        count = algo(
            x.data_ptr(),
            w.data_ptr(),
            None if bias is None else bias.data_ptr(),
            y.data_ptr(),
            workspace.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
            m,
            k,
            n,
            transpose,
            idx,
            results,
        )
        assert count > 0, (count, x.shape, w.shape)
        return y

    class TorchProxy:
        def __getattr__(self, name):
            return getattr(torch, name)

        def mm(self, x, w):
            if enabled in ("all", "mm") or w.shape == enabled:
                if not continuation or w.shape[0] in (768, 384, 192):
                    return calc(x, w)
            return torch.mm(x, w)

    for b, n, m in [(1, 4, 4), (1, 1, 2), (4, 4, 4), (4, 1, 2), (8, 4, 4), (8, 1, 2)]:
        ref = ("icl" if tag == "tail" else "fixed") if continuation else "base"
        record = torch.load(root / f"{ref}-eager-fp32-{b}-{n}-{m}.pt", weights_only=True)[0]
        for chunk, h in enumerate(inputs(d, ids, b, n, m, continuation)):
            samples = (n, m)[chunk] * 1920

            def run_stack(trim):
                opts = {}
                x = h
                if chunk == 0 and (continuation or trim):
                    if tag in ("icl", "tail"):
                        x = h[:, -(12 + n) :]
                        opts = {"full_frames": 72 + n}
                    else:
                        opts = {"conv_frames": 4 * (12 + n)}
                if continuation and trim:
                    opts["output_samples"] = samples
                return stack(x, **opts)[..., -samples:].clamp(-1, 1)

            normal = run_stack(False)
            key = (b, n, chunk + 1) if continuation else (b, n)
            print(
                "case",
                *key,
                "default",
                diff(normal, run_stack(True)),
                "direct-v-graph",
                diff(normal.cpu(), record[chunk]),
            )
            stacklib.torch = TorchProxy()
            if continuation:
                scopes = ("mm", (768, 3840), (384, 1536), (192, 576))
                budgets = (1024, 4096, 16384)
            else:
                scopes = (
                    "all",
                    "pw1",
                    "mm",
                    (1024, 2048),
                    (1536, 12288),
                    (768, 3840),
                    (384, 1536),
                    (192, 576),
                )
                budgets = (1024, 256, 4096)
                for _, block in stack.upsample:

                    def alt(inp, layer=block.pwconv1):
                        return (
                            calc(inp, layer.weight, layer.bias, 1)
                            if enabled in ("all", "pw1")
                            else linear(inp, layer.weight, layer.bias)
                        )

                    block.pwconv1.forward = alt
            for enabled in scopes:
                for cap in budgets:
                    idx = -cap
                    base = run_stack(False)
                    partial = run_stack(True)
                    err = base.float() - partial.float()
                    print(
                        "compare",
                        *key,
                        enabled,
                        idx,
                        "max_rel",
                        float(err.abs().max()),
                        float(err.norm() / base.float().norm()),
                        "baseline-v-native",
                        diff(base, normal),
                    )
            stacklib.torch = torch
            if not continuation:
                for _, block in stack.upsample:
                    del block.pwconv1.forward


if __name__ == "__main__":
    with torch.inference_mode():
        run()

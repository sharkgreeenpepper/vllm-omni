from benchlib import torch, compare, d

with torch.inference_mode():
    torch.manual_seed(77)
    for mode, prefix in [("icl", 72), ("xvec", 0)]:
        for batch in (1, 4):
            c = {}
            codes = torch.randint(0, 2048, (batch, 16, prefix + 1), device="cuda")
            if prefix:
                d._decode_icl_first_chunk(codes, c, prefix)
            else:
                d._decode_xvec_first_chunk(codes, c)
            for i, n in enumerate([2, 4, 8, 16, 25, 25, 3]):
                codes = torch.randint(0, 2048, (batch, 16, n), device="cuda")
                out = d.decode_suffix(codes, c, prefix)
                compare(
                    f"{mode}-{batch}-{i}-{n}",
                    [out, c["suffix_quantized"], c["suffix_conv"]],
                )

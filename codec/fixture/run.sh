#!/usr/bin/env bash
# Run from a vllm-omni checkout containing the five revisions.
set -euo pipefail
: "${TOKENIZER:?Set TOKENIZER to the local speech_tokenizer directory}"
src=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
echo "Results in $out"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TRITON_CACHE_AUTOTUNING=1
q=vllm_omni/model_executor/models
git show 6fd7deb8d38fce000fb3dd38c1ebbacdde60dd21:tests/assets/qwen3_tts/clone_2.wav > "$out/clone_2.wav"
# Transformers 5.14 eager attention builds a scalar from host data during capture.
# Keep this edit in the scratch directory.
tf=$(python3 -c 'import importlib.util; print(importlib.util.find_spec("transformers").submodule_search_locations[0])')
cp -r "$tf" "$out/transformers"
sed -i 's/torch.tensor(0.0, device=mask.device, dtype=dtype)/torch.zeros((), device=mask.device, dtype=dtype)/' "$out/transformers/masking_utils.py"
for arm in base icl tail fixed fixedtail; do
    case "$arm" in
        base) rev=6fd7deb8d38fce000fb3dd38c1ebbacdde60dd21; ref=- ;;
        icl) rev=22f9551bcd8ce12122090cfcc7ccb7f8bfda9486; ref=base ;;
        tail) rev=55c33e6f68e707d58a3cff71c7f96331566f9fd3; ref=icl ;;
        fixed) rev=2b186e360391e2917e6225cc1360dbfcf65b2846; ref=base ;;
        fixedtail) rev=7fb2bedc8a08c2274a6338b85e7fffd5d190734c; ref=fixed ;;
    esac
    mkdir "$out/$arm"
    git archive "$rev" "$q/qwen3_tts" "$q/common/snake_activation.py" "$q/model_local_kv.py" | tar -C "$out/$arm" -xf -
    touch "$out/$arm/vllm_omni/__init__.py"
    export PYTHONPATH="$out/$arm:$out"
    if [ "$arm" = base ]; then
        python3 "$src/encode.py" "$TOKENIZER" "$out/clone_2.wav" "$out"
    fi
    python3 -u "$src/graph.py" "$TOKENIZER" "$out" "$arm" eager,sdpa "$ref" all | tee "$out/$arm.log"
done
python3 "$src/bytes_check.py" "$out" | tee "$out/bytes.log"
if [ "${REPEAT:-0}" = 1 ]; then
    for round in rev final; do
        arms=(base icl tail fixed fixedtail)
        if [ "$round" = rev ]; then arms=(fixedtail fixed tail icl base); fi
        for arm in "${arms[@]}"; do
            PYTHONPATH="$out/$arm:$out" python3 -u "$src/graph.py" "$TOKENIZER" "$out" "$arm" eager - time | tee "$out/$arm.$round.log"
        done
    done
fi
if [ "${STRESS:-0}" = 1 ]; then
    : "${CUDA_HOME:?Set CUDA_HOME for the optional cuBLASLt probe}"
    g++ -I"$CUDA_HOME/include" -O2 -shared -fPIC "$src/split2.cc" -L"$CUDA_HOME/lib64" -L"$CUDA_HOME/lib" -l:libcublasLt.so.13 -o "$out/split2.so"
    for arm in icl fixed tail fixedtail; do
        PYTHONPATH="$out/$arm:$out" python3 -u "$src/stress.py" "$arm" "$TOKENIZER" "$out" | tee "$out/stress-$arm.log"
    done
fi

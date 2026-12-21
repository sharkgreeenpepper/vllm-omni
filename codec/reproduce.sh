#!/usr/bin/env bash
set -eu
: "${TOKENIZER:?Set TOKENIZER to the speech_tokenizer directory}"
root=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
echo "$out"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
q=vllm_omni/model_executor/models
sed '/^with torch.inference_mode():/,$d' "$root/graph.py" > "$out/benchlib.py"
for arm in base icl tail; do
    case "$arm" in
        base) rev=da387adca08cf70ec1422bbae23d8f625d59d50b ;;
        icl) rev=104cae5d69b2c7537bbdffe07be296e7166e6c9d ;;
        tail) rev=d1a7d1b32d7f5af88312b1771caad8b32d6618a7 ;;
    esac
    mkdir "$out/$arm"
    git archive "$rev" "$q/qwen3_tts" "$q/common/snake_activation.py" "$q/model_local_kv.py" | tar -C "$out/$arm" -xf -
    touch "$out/$arm/vllm_omni/__init__.py"
    export PYTHONPATH="$out/$arm:$out"
    python3 -u "$root/graph.py" "$TOKENIZER" "$arm" "$out/pcm"
    if [ "$arm" != icl ]; then
        python3 -u "$root/extra.py" "$TOKENIZER" "$arm" "$out/pcm"
    fi
done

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
        icl) rev=0587865b47f482bc9c6b2f47bb22d27f6c56d8f8 ;;
        tail) rev=a68ab5806b5cbda36a4a593746f1e14dc8167b99 ;;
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

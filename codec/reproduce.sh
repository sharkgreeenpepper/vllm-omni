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
        base) rev=6fd7deb8d38fce000fb3dd38c1ebbacdde60dd21 ;;
        icl) rev=a96bf2f426308246f7c771f9838335dcbc538a2f ;;
        tail) rev=c5e7d03d1f485ec0d72a1743a45ce1084f680e9c ;;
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

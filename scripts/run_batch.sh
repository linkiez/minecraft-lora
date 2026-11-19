#!/usr/bin/env bash
# Run the resource-pack batch with the recommended settings: Qwen-Image-2.1 (native alpha), Lightning 4 steps, 1024 px.
# Every extra argument is passed through and overrides the defaults below, e.g.:
#   scripts/run_batch.sh --only-category item --max-textures 20 --output-root output/test
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

exec "${PYTHON:-python3}" -u scripts/qwen_resourcepack_batch.py \
    --model qwen-image-2.1 \
    --output-root output/resourcepack_1024x_pbr \
    --reference-root texture \
    --expected-reference-root texture \
    --api-url "${COMFYUI_URL:-http://127.0.0.1:8189}" \
    --resolution 1024 \
    --steps 4 \
    --lora-strength 1.0 \
    --category-lora item=minecraft-item-qwen-image-21-r16-step00001400_comfyui.safetensors \
    --category-lora particle=minecraft-particle-qwen-image-21-r16-step00001400_comfyui.safetensors \
    --category-lora block=minecraft-block-qwen-image-21-r16-step00002400_comfyui.safetensors \
    "$@"

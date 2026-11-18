#!/usr/bin/env bash
# Download Qwen-Image-2.1 (bf16), its Lightning/Turbo speed LoRAs and the texture-fix VAE into ComfyUI.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
models=tools/ComfyUI/models
staging=models/qwen_image_2_1_download
hf=.venv/bin/hf
"$hf" download Comfy-Org/Qwen-Image-2.1 \
    diffusion_models/qwen_image_2.1_bf16.safetensors \
    text_encoders/qwen3vl_8b_bf16.safetensors \
    vae/qwen_image_2.1_vae_bf16.safetensors \
    loras/qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors \
    --local-dir "$staging"
"$hf" download lightx2v/Qwen-Image-2.1-Lightning pytorch_lora_weights.safetensors --local-dir "$staging/lightning"
"$hf" download madebyollin/texture-fix-vae-for-qwen-image-2.1 texture_fix_vae_for_qwen_image_2.1_bf16.safetensors --local-dir "$staging/vae"
ln -sf "$PWD/$staging/diffusion_models/qwen_image_2.1_bf16.safetensors" "$models/diffusion_models/"
ln -sf "$PWD/$staging/text_encoders/qwen3vl_8b_bf16.safetensors" "$models/text_encoders/"
ln -sf "$PWD/$staging/vae/qwen_image_2.1_vae_bf16.safetensors" "$models/vae/"
ln -sf "$PWD/$staging/vae/texture_fix_vae_for_qwen_image_2.1_bf16.safetensors" "$models/vae/"
ln -sf "$PWD/$staging/loras/qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors" "$models/loras/"
ln -sf "$PWD/$staging/lightning/pytorch_lora_weights.safetensors" "$models/loras/qwen_image_2.1_lightning_4step.safetensors"
echo "download complete"

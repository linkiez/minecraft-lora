#!/usr/bin/env bash
# Train a category LoRA for Qwen-Image-2.1 with Musubi Tuner (dev branch, qwen_image_21 scripts).
#
# The recipe follows the stability findings for 2.1 LoRAs (musubi-tuner issue #1163): bf16 base and text encoder (no
# FP8), rank equal to alpha, a low constant learning rate, resolution-dependent shift, weight decay, and a step budget
# with frequent saves, because quality degrades after roughly a thousand steps; compare the saved checkpoints.
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

usage() {
    printf 'Usage: %s --dataset-config FILE --output-dir DIR --output-name NAME [--max-steps N]\n' "$0"
}

dataset_config="" output_dir="" output_name="" max_steps=1500
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --dataset-config) dataset_config="$2"; shift 2 ;;
        --output-dir) output_dir="$2"; shift 2 ;;
        --output-name) output_name="$2"; shift 2 ;;
        --max-steps) max_steps="$2"; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
[[ -n "$dataset_config" && -n "$output_dir" && -n "$output_name" ]] || { usage >&2; exit 2; }

python_bin="$project_root/.venv-musubi/bin/python"
accelerate_bin="$project_root/.venv-musubi/bin/accelerate"
musubi_src="$project_root/tools/musubi-tuner/src/musubi_tuner"
dit="$project_root/tools/ComfyUI/models/diffusion_models/qwen_image_2.1_bf16.safetensors"
official="$project_root/models/qwen_image_2_1_official"
mkdir -p "$output_dir"

printf 'Phase 1/3: caching RGBA VAE latents.\n'
"$python_bin" "$musubi_src/qwen_image_21_cache_latents.py" \
    --dataset_config "$dataset_config" --vae "$official/vae" --vae_tiling --skip_existing

printf 'Phase 2/3: caching Qwen3-VL text and reference features (bf16).\n'
"$python_bin" "$musubi_src/qwen_image_21_cache_text_encoder_outputs.py" \
    --dataset_config "$dataset_config" --text_encoder "$official/text_encoder" --batch_size 1 --skip_existing

resume_args=()
latest_state="$(find "$output_dir" -mindepth 1 -maxdepth 1 -type d -name "${output_name}*-state" -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2- || true)"
if [[ -n "$latest_state" ]]; then
    printf 'Resuming from state: %s\n' "$latest_state"
    resume_args=(--resume "$latest_state")
fi

printf 'Phase 3/3: training for %s steps.\n' "$max_steps"
"$accelerate_bin" launch --num_cpu_threads_per_process 1 --mixed_precision bf16 \
    "$musubi_src/qwen_image_21_train_network.py" \
    --dit "$dit" \
    --dataset_config "$dataset_config" \
    --sdpa --mixed_precision bf16 --gradient_checkpointing \
    --network_module networks.lora_qwen_image_21 --network_dim 16 --network_alpha 16 \
    --optimizer_type AdamW --optimizer_args weight_decay=0.01 --learning_rate 5e-5 --max_grad_norm 1.0 \
    --lr_scheduler constant_with_warmup --lr_warmup_steps 50 \
    --timestep_sampling qwen_shift --weighting_scheme none \
    --max_train_steps "$max_steps" --save_every_n_steps 200 --save_state \
    --max_data_loader_n_workers 2 --persistent_data_loader_workers \
    --seed 42 --blocks_to_swap 8 \
    --output_dir "$output_dir" --output_name "$output_name" \
    "${resume_args[@]}"

printf 'Converting checkpoints for ComfyUI.\n'
for checkpoint in "$output_dir/$output_name"*.safetensors; do
    [[ "$checkpoint" == *_comfyui.safetensors ]] && continue
    converted="${checkpoint%.safetensors}_comfyui.safetensors"
    [[ -f "$converted" ]] || "$python_bin" "$musubi_src/convert_lora.py" \
        --input "$checkpoint" --output "$converted" --target other --diffusers_prefix transformer
done
printf 'Training finished: %s\n' "$output_dir"

# Configuration reference

Everything you can configure: directories, command-line options, the ComfyUI workflow, the per-category policy, and
the training configs. For a walkthrough, see the [user guide](user-guide.md).

## Directories

All paths are relative to the project root unless you pass absolute ones. The data folders are created by you and
ignored by git.

| Path | Purpose |
|---|---|
| `original/assets/` | Extracted vanilla textures |
| `mods/assets/` | Extracted mod textures |
| `texture/` | Reference resource pack (`texture/assets/...`, optional `texture/pack.png`) |
| `datasets/lora_prep/` | Crosswalk CSVs from `prepare_lora_crosswalk.py` |
| `datasets/qwen_edit_pairs*/` | Training datasets (`control/`, `target/`, `metadata.jsonl`, caches) |
| `models/` | Training files and trained LoRAs |
| `output/` | Generated packs |
| `tools/ComfyUI/`, `tools/musubi-tuner/` | The external tools |
| `.venv/`, `.venv-comfy/`, `.venv-musubi/` | Python environments (project, ComfyUI, training) |

## `scripts/run_batch.sh`

A wrapper around `qwen_resourcepack_batch.py` with the recommended fast settings. Extra arguments are appended and
override these defaults.

| Setting | Value |
|---|---|
| `--output-root` | `output/resourcepack_1024x_pbr` |
| `--reference-root`, `--expected-reference-root` | `texture` |
| `--api-url` | `$COMFYUI_URL`, default `http://127.0.0.1:8189` |
| `--resolution` | `1024` |
| `--model` | `qwen-image-2.1` |
| `--steps` | `4` (the workflow loads the Lightning 4-step LoRA) |

Environment variables: `PYTHON` (interpreter, default `python3`) and `COMFYUI_URL` (ComfyUI address).

## `scripts/qwen_resourcepack_batch.py`

Generates the pack. Run `python scripts/qwen_resourcepack_batch.py --help` for the same list.

| Option | Default | Description |
|---|---|---|
| `--output-root` | required | Folder that receives the pack |
| `--source-root` | `.` | Folder that contains `original/`, `mods/`, and `texture/pack.png` |
| `--reference-root` | `texture` | Reference pack. Textures it contains are skipped, and its normal/specular maps are reused |
| `--expected-reference-root` | `texture` | Pack used by `--compare-expected` |
| `--style-reference-root` | `datasets` | Folder with the paired training datasets, used as style references for categories that use them |
| `--model` | `qwen-image-2.1` | `qwen-image-2.1` draws its own alpha (RGBA VAE). `qwen-image-edit-2511` is the earlier path: cutouts are drawn on a key colour and keyed out, and the LoRA, style-reference, speed-LoRA and upscale options below apply to it only |
| `--workflow` | `configs/qwen_image_2_1_edit.json` (2.1) or `configs/qwen_gguf_lora_preflight.json` (2511) | ComfyUI workflow template |
| `--comfy-root` | `tools/ComfyUI` | ComfyUI checkout (the batch uploads inputs and reads outputs there) |
| `--api-url` | `http://127.0.0.1:8189` | ComfyUI address |
| `--resolution` | `2048` | Longest side of each output texture, in pixels |
| `--steps` | `12` | Sampler steps. Use `4` with `--speed-lora` |
| `--speed-lora` | none | Step-distillation LoRA in `models/loras/`. Runs without guidance and from full noise |
| `--workers` | `3` | Textures in flight at once, so CPU work overlaps the GPU |
| `--upscale-model` | none | Optional upscale model from `tools/ComfyUI/models/upscale_models/` applied to the input |
| `--upscale-category CATEGORY` | all | Apply `--upscale-model` only to this category. Repeatable. `run_batch.sh` upscales `item` only |
| `--lora-strength` | `0.8` | Strength of the category LoRA |
| `--category-lora CATEGORY=FILE` | block and item defaults (2511); none (2.1) | Style LoRA for `item`, `block`, `particle`, or `environment`. Repeatable. With Qwen-Image-2.1 only the given categories get a LoRA, chained after the Lightning LoRA; the others render zero-shot |
| `--normal-strength` | `2.0` | Strength of generated normal maps |
| `--max-textures` | `0` (all) | Stop after this many textures |
| `--texture PATH` | all | Process only this pack-relative path (for example `assets/mod/textures/block/x.png`). Repeatable |
| `--only-qwen` | off | Process only the model-driven categories (`item`, `block`, `particle`, `environment`) |
| `--only-category CATEGORY` | all | Process only that category (`item`, `block`, `particle`, `environment`, `entity`). Repeat the option to combine several (`--only-category block --only-category item`) |
| `--compare-expected` | off | Compare each result with the texture of the same path under `--expected-reference-root` |
| `--min-expected-edge-similarity` | `0.0` | With `--compare-expected`, fail a texture below this edge similarity |
| `--min-expected-composite-score` | `0.0` | With `--compare-expected`, fail a texture below this composite score |
| `--overwrite` | off | Regenerate textures that already exist in the output |

Notes:

- A texture that fails is reported (`Texture failed: ...`) and counted, the run continues, and the exit code is 1 at the
  end.
- The output folder holds a lock file while a run is active. A stale lock from a dead process is removed automatically.

## Output files

For each texture `X.png` that is generated:

| File | Written when |
|---|---|
| `X.png` | Always |
| `X.png.mcmeta` | The source has animation metadata |
| `X_n.png` | Not a GUI texture. LabPBR normal: red/green = X/Y in DirectX orientation, blue = ambient occlusion (255 = none), alpha = height (255 = surface, lower = deeper) |
| `X_s.png` | Not a GUI texture. LabPBR specular: red = perceptual smoothness, green = F0 or metal id, blue = porosity, alpha = emission (255 = none) |

The pack root also gets `pack.mcmeta` (`pack_format` 34) and `pack.png` when `texture/pack.png` or `./pack.png` exists.
**How the LabPBR maps are estimated** (constants at the top of `scripts/generate_pbr_maps.py`; layout from the
[LabPBR 1.3 standard](https://shaderlabs.org/wiki/LabPBR_Material_Standard)):

| Channel | Estimated from |
|---|---|
| Normal X/Y | Gradient of the blurred luminance, scaled by `--normal-strength` |
| Normal blue (AO) | Pixels darker than their surroundings are cavities, up to 50 % occlusion |
| Normal alpha (height) | Luminance relative to the brightest point of the texture, using 60 % of the depth range; never 0 |
| Specular red (smoothness) | Brightness and local detail |
| Specular green | The file name: `iron`, `steel`, `anvil`, `chain` give metal id 230; `gold` 231; `aluminum` 232; `chrome` 233; `copper` 234; `lead` 235; `platinum` 236; `silver` 237; `metal`, `bronze`, `brass` 255 (generic metal). Everything else is a dielectric with F0 = 10 (about 4 %). Names with `ore` or `raw` are never metal, because the stone around the ore would be shaded as metal |
| Specular blue | Porosity from the name: sand 64, wool and carpet 38, planks, log, wood, and stem 12; 0 otherwise and for metals |
| Specular alpha | Names with `lava`, `fire`, `torch`, `lantern`, `light`, `magma`, `redstone`, `glow`, or `emissive` emit in proportion to brightness (up to 254); everything else is 255 (no emission) |

Reference-pack maps are reused unchanged when `--reference-root` has them. Sheets larger than the PBR size limit are
written without maps.

## Per-category policy

Defined in `scripts/purebdcraft_creative.py`.

| Category | Matched by path segment | Denoise (12-step path) | Default LoRA | Style reference |
|---|---|---|---|---|
| `block` | `block` | 0.9 | `minecraft-block-qwen-edit-2511-r16` | none |
| `item` | `item` | 0.8 | `minecraft-item-qwen-edit-2511-r16` | none |
| `particle` | `particle` | 0.5 | workflow default | paired target, if available |
| `environment` | `environment` | 0.45 | workflow default | paired target, if available |
| other (generic) | anything else except entity and GUI | 0.65 | workflow default | paired target, if available |
| `entity`, `gui` | `entity`, `gui` | not sent to the model (entity: redrawn with Qwen-Image-2.1, see `scripts/atlas_rendering.py`) | none | none |

A source of 8 px or less that is not a block (997 particles, such as a 3 x 3 leaf) is never sent to the model: given only
the name it invented a whole tree or flower on a cloud. It is enlarged with Scale2x (`scripts/pixel_art_upscale.py`), which
keeps its shape and colours.

A texture that is exactly an integer nearest-neighbour enlargement of smaller art (a spell icon stored at 64 px that is
the 16 px art with 4 x 4 blocks; `scripts/native_resolution.py`) is drawn from the art itself. Given the enlarged copy the model
keeps the blocks as a mosaic in the background and redraws only the object on top; given the native art it paints the
whole picture. Art is never reduced below 16 px, and the output size is the same.

MineColonies citizen skins (`entity/citizen/<style>/`, 8 styles, about 3400 skins) use the atlas body plus a definition sentence
(`citizen_skin` in `scripts/qwen21_renderer.py`): fabric weave, stitching, hair strands, crisp edges, only where the skin
already has them. To tune it, pass `--body citizen_skin` to `scripts/tune_qwen21_prompts.py`; `--body atlas` does not reach it.

With `--speed-lora`, denoise is always 1.0 (sampling from full noise) and guidance is off. Block prompts mirror the
captions the block LoRA is trained on, and block generation deliberately uses no style reference image: a second image
made the model copy objects from it.

Item icons use no style reference either (it recoloured the icon with the reference's palette). The 16 px icon is first enlarged by `4xNomos8kDAT` (`--upscale-category item`): from the plain pixel grid the model copies square pixels and staircase outlines, even without the LoRA. Icons skip the block refinement (it mixed the blurred source into the drawing as blotches), and an icon whose keying fails takes the source alpha instead of the model's own backdrop. Every item with a
transparent background is redrawn on a key colour with its own prompt and keyed out by script, exactly like the block
cutouts described below; UV-sheet and dense-surface exceptions apply to blocks only.

**Qwen-Image-2.1** (`scripts/qwen21_renderer.py`, `scripts/cutout_rendering.py`). The source goes to the model with its
alpha, enlarged by `4xNomos8kDAT` inside the workflow, and the prompt is built per category from the texture path
(the RGBA wording "This is an RGBA image with transparency ... the background is transparent" for transparent
sources). For a cutout, the drawn alpha is cleaned (below 32 is background, above 224 is solid). Enchanted books (an `enchanted_book` folder or
file name) get their own prompt that keeps a rigid closed book with a flat cover emblem. Face icons (an `entity_icon` folder, the
minecolonies citizen portraits) get a close-up portrait prompt and their colours matched to the source's (the model
lightened every skin tone). Cutout blocks that are neither dense nor UV sheets (saplings, flowers) get a sprite prompt
that keeps every leaf and petal separate. Textures of one group (mod, folders and the shortest name prefix shared with
a sibling, `scripts/texture_groups.py`) share one seed, and every prompt states the mod and folders as context. An armour set
is one group across folders: its inventory icons (`item/scarlet_robe_chest`) and its worn-model UV maps (`armor/scarlet_robe`,
`models/armor/iron_layer_1`, `entity/equipment/humanoid/iron`) share a seed (`armor_set`). No prompt asks for a margin or a
smaller drawing, because the model then zooms the object out (a quiver came back at 89 % of its size). The remaining
drift (the drawing 2 to 5 % narrower and about 3 % left of the source) comes from the 4-step Lightning LoRA: without it
(20 steps) or with `qwen_image_2.1_turbo_lora_avg_rank_178_bf16` the scale is 1.000 and the shift 0.0 %, but the turbo
drawings were blurrier and less faithful (stone, flame, a chest piece turned into a blob), so Lightning stays and every
drawing with transparency is registered to its source (`scripts/layout_registration.py`). Every cutout (item,
block, particle) keeps the outline the model drew; the source outline is imposed only on UV sheets and dense surfaces,
which take the source alpha. Any drawing with a patch of copied pixel art (`scripts/mosaic_detection.py`) is redrawn on another
seed and the least pixelated one is kept. Opaque textures, UV sheets and dense surfaces take the source alpha. Blocks
still go through the block refinement and the greyscale guard.

The rest of this section describes the `qwen-image-edit-2511` path.

**Blocks with transparency** (`scripts/qwen_cutout_keying.py`):

| Constant | Value | Meaning |
|---|---|---|
| `KEY_COLOURS` | magenta, cyan, green | Candidates for the flat key colour. The one furthest from the object's colours is used |
| `KEY_DISTANCE_LOW` / `KEY_DISTANCE_HIGH` | 70 / 140 | Colour distance from the key (0 to 441) below which a pixel is background and above which it is object |
| `SILHOUETTE_GROW_PER_SOURCE_PIXEL` | 0.25 | How far, in source pixels, the drawing may extend beyond the source silhouette |
| `MIN_KEYED_COVERAGE` | 0.35 | Minimum share of the silhouette the keyed drawing must cover; below it the texture falls back to the source outline |
| `GLOW_MAX_WHITENING` / `GLOW_TOLERANCE` | 0.7 / 40 | The model often paints a pale halo around the object. A lightened key colour (up to 70 % of the way to white) that touches the background is removed as glow, so white objects survive |
| `TINT_HUE_TOLERANCE` / `MAX_ACCEPTABLE_TINT` | 12 / 0.03 | Share of visible pixels sharing the key's hue above which the model is judged to have tinted the drawing (for example cyan leaves on a cyan background) |
| `CONTOUR_SMOOTHING_PER_SOURCE_PIXEL` | 0.12 | The model copies the stair steps of the 16 px source into its outline. The alpha contour is blurred by this many source pixels and re-steepened, which rounds steps and thin spikes |
| `TINT_SPECK_MAX_AREA_FRACTION` | 0.004 | Key-hued blobs smaller than this share of the image are hidden as background leftovers; larger ones count as a tinted drawing |
| `MAX_KEY_ATTEMPTS` | 2 | A tinted render is redone once on the key colour furthest from the colours the model actually drew; the cleaner attempt wins |
| `MAX_SILHOUETTE_MISMATCH` | 0.2 | Share of the source's visible pixels the drawing may leave empty. Above it the outer shape has changed, and the texture is redone with the exact source outline |
| `UV_SHEET_RECTANGULARITY` | 0.8 | Sources whose visible pixels form rectangular islands are the unwrapped faces of a block model. They are never keyed and always keep the exact source outline, because a key background makes the model redraw the sheet as one object |
| `MAX_OVERFLOW` / `OVERFLOW_MARGIN_PER_SOURCE_PIXEL` | 0.25 / 1.0 | A keyed drawing whose area beyond the margin around the source silhouette exceeds this share of the silhouette is another object than the source and is rejected |
| `MAX_LAYOUT_ATTEMPTS` | 2 | Seeds tried when the keyed drawing abandons the source layout, before the exact source outline is used |
| `DENSE_CUTOUT_COVERAGE` | 0.6 | Sources at least this opaque are surfaces with small openings (leaves, grates). The model cannot place the openings where the source has them, so they are never keyed and keep the exact source outline |
| `SOLID_EROSION_PER_SOURCE_PIXEL` | 0.05 | How far the solid area is shrunk before edge colours are borrowed from it, so the antialiased mix of drawing and key never shows as a coloured fringe |

The key colour is measured on the render, where the source silhouette is empty, because the model never reproduces it
exactly. Any source with a fully transparent background uses this path. Partially transparent content, such as a glass
pane, is drawn solid and gets its source opacity back after keying. Fully translucent sources without a transparent
background, animated sources, and failed keying use the source alpha instead. Other quality constants (low-frequency colour anchoring, source-guide mix,
animation motion strength) are at the top of `scripts/qwen_texture_processing.py`.

**Variant consistency** (`scripts/harmonise_variants.py`): after the batch, textures of one directory that share a
family name (`respawn_anchor_side0` to `side4`, `lamp_on` / `lamp_off`, `level_1` to `level_3`) and whose sources
differ in at most 12 % of their visible pixels (`MAX_VARIANT_DIFFERENCE`) are rebuilt as the first member's drawing
plus their own drawing where the sources differ. Variants that differ more, such as growth stages, only share the
render seed. The pass can also be run on an existing pack:

```bash
python scripts/harmonise_variants.py --pack-root output/resourcepack_1024x_pbr
```

**Item sequences** (`scripts/item_sequences.py`, Qwen-Image-2.1 only): item textures of one directory that share a
family name (`bow_pulling_0` to `_2`, `compass_00` to `_31`) and whose later frames reuse the first frame's colours
(at least 95 % of their visible pixels, `MIN_PALETTE_COVERAGE`) are one sequence. The first frame is rendered first;
every later frame is rendered after it with the same seed and rebuilt like a block variant: the first frame's drawing
where its source is unchanged, its own drawing where the source differs (the pulled string). Numbered items with
other colours (`unique_dagger_1` / `_2`) and animated items stay independent.

## ComfyUI workflow (`configs/qwen_gguf_lora_preflight.json`)

The batch loads this API-format workflow and edits it for every render (image, prompt, seed, steps, LoRA, size).

| Node | Type | Setting in the file |
|---|---|---|
| 1 | `UnetLoaderGGUFAdvanced` | `qwen-image-edit-2511-Q6_K.gguf` |
| 2 | `LoraLoaderModelOnly` | `minecraft-artistic-qwen-edit-2511-r16.safetensors` (replaced per category) |
| 3 | `ModelSamplingAuraFlow` | `shift` 3.1 |
| 5 | `CLIPLoader` | `qwen_2.5_vl_7b_fp8_scaled.safetensors`, type `qwen_image`, device `default` (GPU) |
| 6 | `VAELoader` | `qwen_image_vae.safetensors` |
| 9, 10 | `TextEncodeQwenImageEditPlus` | Positive and negative conditioning |
| 14 | `KSampler` | `euler`, `simple`; steps, seed, and denoise are set per render; `cfg` 4.0 (1.0 with `--speed-lora`) |

With `--speed-lora`, the batch inserts an extra `LoraLoaderModelOnly` node for the speed LoRA and points the negative
conditioning at the positive one, because guidance is off. To use other model files, edit the names in this file.

## Dataset preparation

**`scripts/extract_jar_textures.py`**

| Option | Default | Description |
|---|---|---|
| `--jars-dir` | required | Folder with `*.jar` files |
| `--output-dir` | `mods/assets` | Destination, without the leading `assets/` segment |

**`scripts/prepare_lora_crosswalk.py`**

| Option | Default | Description |
|---|---|---|
| `--original-assets` | `original/assets` | Vanilla assets |
| `--mods-assets` | `mods/assets` | Mod assets (they override vanilla) |
| `--resource-assets` | `texture/assets` | Reference pack assets |
| `--output-dir` | `datasets/lora_prep` | Where the CSVs and `summary.json` go |

**`scripts/prepare_qwen_edit_training_dataset.py`**

| Option | Default | Description |
|---|---|---|
| `--pairs-csv` | `datasets/lora_prep/pairs.csv` | Pairs to turn into a dataset |
| `--output-root` | `datasets/qwen_edit_pairs` | New dataset folder. It must not exist yet |
| `--category` | all | `item`, `block`, `entity`, `gui`, `environment`, or `particle`. Repeatable |

## Training

**`scripts/train_qwen_edit_2511_lora.sh`**

| Option | Default | Description |
|---|---|---|
| `--dataset-config FILE` | `configs/qwen_edit_2511_dataset.toml` | musubi-tuner dataset config |
| `--output-dir DIR` | `models/lora_qwen_edit_2511_minecraft` | Where checkpoints and the final LoRA go |
| `--output-name NAME` | `minecraft-artistic-qwen-edit-2511-r16` | Base name of the LoRA file |
| `--expected-pairs N` | counted from the dataset's `metadata.jsonl` | Pair count that marks a cache as complete |

The script expects the files from `scripts/setup_models.sh --training` under `models/qwen_training/split_files/`
and the training environment at `.venv-musubi`. Fixed hyperparameters (edit the script to change them): LoRA rank
and alpha 16, learning rate 5e-5, AdamW 8-bit, two epochs, bf16 with fp8 base weights, 45 blocks swapped to CPU,
gradient checkpointing, seed 42.

**Dataset configs** (`configs/qwen_edit_2511_dataset.toml`, `..._block_dataset.toml`, `..._item_dataset.toml`) use the
musubi-tuner dataset format:

| Key | Value | Meaning |
|---|---|---|
| `resolution`, `control_resolution` | `[1024, 1024]` | Training resolution of target and control images |
| `batch_size`, `num_repeats` | 1, 1 | Batch size and repeats per epoch |
| `enable_bucket`, `bucket_no_upscale` | true, false | Aspect-ratio bucketing |
| `image_jsonl_file` | `datasets/<name>/metadata.jsonl` | Pair list written by the dataset script |
| `cache_directory` | `datasets/<name>/cache_1024` | Where latents and text-encoder outputs are cached |

See the musubi-tuner documentation (`tools/musubi-tuner/docs/dataset_config.md`) for all keys.

## Other tools

**`scripts/setup_models.sh`**: `--comfy-root DIR`, `--training`, `--training-root DIR`, `--no-lightning`.

**`scripts/generate_pbr_maps.py`**: adds normal and specular maps to an existing pack.

| Option | Default | Description |
|---|---|---|
| `--pack-root` | required | Pack to process |
| `--reference-root` | `texture` | Reference pack whose maps are reused when they exist |
| `--normal-strength` | `2.0` | Normal-map strength |
| `--overwrite` | off | Replace existing maps |

**`scripts/compare_expected_result.py`**: compares one generated texture with an expected one.

| Option | Description |
|---|---|
| `--relative-path` | Required. Pack-relative path of the texture |
| `--reference-root` | Pack holding the expected texture |
| `--output-root` | Pack holding the result (default `output/resourcepack_1024x_pbr`) |
| `--expected-path`, `--result-path` | Compare these two files directly instead |

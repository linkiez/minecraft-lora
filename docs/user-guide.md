# User guide

This guide walks through the whole workflow: preparing assets, training LoRAs, generating a pack, using it, and fixing
common problems. Install everything first ([installation guide](installation.md)). Every option mentioned here is
listed in the [configuration guide](configuration.md).

```
JARs ──► original/ + mods/ ──┐
reference pack ──► texture/ ─┼─► crosswalk ─► dataset ─► train LoRA ─┐
                             │                                        ▼
                             └──────────────► batch generation ◄── ComfyUI + models
                                                     ▼
                                          output/<pack>/ (albedo + _n + _s)
```

## 1. Prepare your assets

The batch reads three folders from the project root. All of them are ignored by git.

| Folder | Contents | Used for |
|---|---|---|
| `original/assets/` | Textures of the vanilla game | Source textures |
| `mods/assets/` | Textures of your mods | Source textures (they override vanilla on a name clash) |
| `texture/` | The reference resource pack, unzipped (`texture/assets/...`, optionally `texture/pack.png`) | Defines which textures are skipped, supplies the pack icon, and is the training target |

**Extract the vanilla game and your mods.** Both are JAR files. Put the JAR you want in a directory and run:

```bash
# Vanilla client JAR: usually ~/.minecraft/versions/<version>/<version>.jar
mkdir -p /path/to/vanilla && cp ~/.minecraft/versions/1.21.1/1.21.1.jar /path/to/vanilla/
python scripts/extract_jar_textures.py --jars-dir /path/to/vanilla --output-dir original/assets

# Mods
python scripts/extract_jar_textures.py --jars-dir /path/to/mods --output-dir mods/assets
```

The extractor copies each `assets/<namespace>/textures/**/*.png` and its `.mcmeta` animation file, never overwrites an
existing file, and ignores paths that would escape the output folder.

Then list the textures of `item` folders that are the skin of a 3D model (a hammer, an umbrella, a lute, a pistol), not
an icon. The model draws a whole object over such a sheet unless it is rendered as an atlas, and only the models in the
jars say which textures they are:

```bash
python scripts/uv_model_textures.py --jars-dir /path/to/mods     # writes mods/uv_model_textures.json
```

It reads each jar's models: textures of models with `elements`, their `_e`/`_glow`/`_overlay` layers of the same size,
and GeckoLib textures (matched by the geometry's name and texture size). Without the manifest those items are drawn as
icons.

**Unzip the reference pack** into `texture/` so that `texture/assets/minecraft/textures/...` exists. Use a pack whose
license lets you use it this way (see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).

The textures to generate are then "everything under `original/` and `mods/` that `texture/` does not contain".

## 2. Choose where the LoRAs come from

Qwen-Image-2.1 (the default model) works without a style LoRA, and `scripts/run_batch.sh` uses none: every category
renders zero-shot. To add a style LoRA for a category, pass `--category-lora CATEGORY=FILE` (with `--lora-strength`);
the file must be in `tools/ComfyUI/models/loras/`. Train one (next section) or copy in a LoRA you already have.
LoRAs trained on a reference pack move the result closer to that pack, which is not always the look you want: compare
both before regenerating everything.

## 3. Train the category LoRAs

Training teaches the model your reference pack's style from pairs of "plain texture" and "the same texture in the
reference pack". Skip this section if you bring your own LoRAs.

**Step 1: pair the textures.** The crosswalk lists which vanilla/mod textures also exist in the reference pack.

```bash
python scripts/prepare_lora_crosswalk.py
```

It writes `datasets/lora_prep/pairs.csv` (the pairs) plus `base_only.csv`, `resourcepack_only.csv`, `all_base.csv`,
split files, and `summary.json`. Check `pairs_total` in the summary: the more pairs, the better the style transfer.

**Step 2: keep only pairs in the target style.** `texture/` is often several packs merged together. When it was
built from the game's `resourcepacks` folder, drop the pairs whose reference texture came from a pack in another style:

```bash
python scripts/filter_pairs_by_pack.py --packs-dir /path/to/minecraft/resourcepacks \
  --pairs-csv datasets/lora_prep/pairs.csv --output-csv datasets/lora_prep/pairs_style.csv --pack-pattern 'bdcraft|sphax'
```

Then drop the pairs whose reference shows a different object than the plain texture (packs sometimes keep a texture
under a name the mod has since reused). Both are compared with CLIP image embeddings; the first run downloads
`openai/clip-vit-large-patch14`:

```bash
python scripts/filter_pairs_by_similarity.py --pairs-csv datasets/lora_prep/pairs_style.csv \
  --output-csv datasets/lora_prep/pairs_clean.csv --threshold block=0.55 --threshold item=0.6 --threshold particle=0.6
```

Pixel art and its repaint never look identical to CLIP, so the thresholds are low; they were chosen by inspecting
pairs around them. Below 0.55 for blocks and 0.6 for icons, most pairs show another object.

**Step 3: build one dataset per category.**

```bash
for category in block item particle; do
  python scripts/prepare_qwen_edit_training_dataset.py --pairs-csv datasets/lora_prep/pairs_clean.csv \
    --category "$category" --output-root "datasets/qwen_edit_pairs_${category}" --holdout 15
  python scripts/upscale_training_controls.py --dataset-root "datasets/qwen_edit_pairs_${category}"  # ComfyUI running
done
```

Each dataset gets `control/` (the plain texture), `target/` (the reference-pack texture), a caption per pair,
`metadata.jsonl`, and `holdout.csv` (pairs kept out of training for step 5). The command refuses to write into an
existing folder, so delete or rename an old one first.

- **Only real repaints are kept.** A pair is skipped unless the reference texture is at least four times wider than
  the plain one (`--min-target-scale 4`). Same-resolution and 2x targets are pixel art and teach the LoRA to answer
  with square pixels.
- **Long animations are sampled.** At most four evenly spread frames per animation (`--max-frames 4`); otherwise a
  128-frame water animation outweighs dozens of textures.
- **Samples look exactly like generation inputs** (`scripts/training_pair_view.py`). Both images keep their alpha
  channel; transparent blocks the batch draws on their material colour are flattened the same way; the caption is the
  very prompt the batch sends. `--model qwen-image-edit-2511` builds the older, key-colour samples instead.
- **Controls are upscaled** by `upscale_training_controls.py` with the model the generation workflow applies
  (`4xNomos8kDAT`, alpha scaled separately), so the LoRA learns from the input it gets at generation time.

**Step 4: train.** One run per category (stop ComfyUI first; training needs the whole GPU):

```bash
for category in item particle block; do
  scripts/train_qwen_image_21_lora.sh \
    --dataset-config "configs/qwen_image_21_${category}_dataset.toml" \
    --output-dir "models/lora_qwen_image_21_minecraft_${category}" \
    --output-name "minecraft-${category}-qwen-image-21-r16"
done
```

The script caches VAE latents and text-encoder outputs (skipped when complete), trains 1500 steps (`--max-steps`),
saves a checkpoint every 200 steps, and converts every checkpoint to ComfyUI format (`*_comfyui.safetensors`). If it is
interrupted, rerun the same command and it resumes from the latest state. On an RTX 4090 a step takes about 5.5 s, so
1500 steps take about 2 h 20 min. Give large datasets more steps: about 3 passes over the samples worked for icons.

**Step 5: pick the checkpoint.** The training loss keeps falling, so it does not say which checkpoint is best. Render
the held-out pairs with every checkpoint and with no LoRA (ComfyUI running):

```bash
python scripts/evaluate_qwen21_loras.py --holdout datasets/qwen_edit_pairs_item/holdout.csv \
  $(for f in models/lora_qwen_image_21_minecraft_item/*_comfyui.safetensors; do printf -- '--lora %s ' "$f"; done) \
  --output output/lora_eval/item
```

It links the checkpoints into ComfyUI's LoRA folder and writes `contact_sheet.jpg` (source, reference, one column per
variant), the drawings, and `scores.csv` (CLIP similarity to the reference). Pick the checkpoint that looks best and
scores above zero-shot, then pass it with `--category-lora`. If none beats zero-shot, leave the category without a
LoRA.

## 4. Generate the resource pack

Start ComfyUI ([installation, step 5](installation.md#5-start-comfyui)), activate the project environment, then run
the batch. `scripts/run_batch.sh` applies the recommended fast settings and forwards any extra option to the batch.

```bash
source .venv/bin/activate
scripts/run_batch.sh                       # all missing textures, 1024 px, 4 steps
```

Common variations:

```bash
scripts/run_batch.sh --only-category block               # one category (block, item, particle, environment, entity)
scripts/run_batch.sh --only-category block --only-category item   # several categories in one run
scripts/run_batch.sh --max-textures 10 --output-root output/test    # a quick trial in a separate folder
scripts/run_batch.sh --texture assets/mod/textures/block/gem.png --overwrite   # one texture, regenerate it
scripts/run_batch.sh --workers 4                         # more textures in flight at once
```

To call the batch directly, without the fast defaults (note that its own defaults are `--resolution 2048 --steps 12`):

```bash
python scripts/qwen_resourcepack_batch.py \
  --output-root output/resourcepack_2048x_pbr \
  --reference-root texture \
  --resolution 2048 \
  --steps 12 \
  --lora-strength 1.0 \
  --category-lora item=minecraft-item-qwen-image-21-r16-step00001400_comfyui.safetensors
```

**What happens to each texture**

| Category | Treatment |
|---|---|
| `block` | Restyled as a flat, tileable face texture. Cutouts keep the outline the model drew; UV sheets and dense surfaces keep the source outline. Animated blocks reuse one render for all frames. |
| `item` | Restyled as a cartoon icon; the outline is the one the model drew, not the source's. Enchanted books have their own prompt so they stay rigid books with a flat cover emblem. |
| `particle`, `environment`, other | Restyled with the category prompt; cutouts keep the outline the model drew. Generic textures laid out as a UV atlas (armour, models, flags: two or more rectangular islands) take the entity atlas path. |
| `entity` | With Qwen-Image-2.1 the UV atlas is redrawn: the islands are extended into the gaps so the model sees no edges to outline, the drawing is cut with the source alpha enlarged without interpolation, and its colours are matched to the source's globally (Lab mean and spread), which fixes hue drift without smearing details across regions. The model also returns the layout a few percent narrower and shifted left, so the drawing is registered to the source (`scripts/layout_registration.py`) before the alpha is applied; otherwise the artwork sits left of its islands with a margin on the right. With the 2511 model it is only enlarged with Scale2x (`scripts/pixel_art_upscale.py`). PBR maps are generated. |
| `gui` | Not sent to the model: enlarged with Scale2x, which keeps straight edges, rectangle corners and transparency crisp and smooths only diagonal steps; no PBR maps. Mod `screens` folders count as GUI. |

**Speed and resuming.** With the Lightning LoRA one render takes about 8 seconds on an RTX 4090, and `--workers`
keeps the GPU busy while the CPU finishes other textures. A texture that already exists in the output folder is
skipped, so after an interruption you simply run the same command again; missing `_n`/`_s` maps are completed. Use
`--overwrite` to regenerate. Only one batch may write to an output folder at a time.

**Why fast mode samples from full noise.** With the 4-step Lightning LoRA the batch always samples from full noise
and uses no guidance. Starting from a partly noised copy of the source, which is what the 12-step path does,
makes the distilled model return a blurred copy of the source, so the `--speed-lora` path ignores the per-category
denoise values.

## 5. Use the pack

The output folder is a complete resource pack (`pack.mcmeta`, optional `pack.png`, and `assets/`). Zip its **contents**
so `pack.mcmeta` sits at the top level, then drop the zip into the game's `resourcepacks` folder:

```bash
cd output/resourcepack_1024x_pbr && zip -r ../my-pack.zip . -x '.qwen_resourcepack_batch.lock'
```

- `pack.mcmeta` declares `pack_format` 34 (Minecraft 1.21 to 1.21.1). Edit it for another version.
- The pack contains only the textures the reference pack lacks, so it does not overlap with the reference pack; enable
  both.
- Items get no `_n`/`_s` maps (`NO_PBR_CATEGORIES` in `scripts/generate_pbr_maps.py`): they are flat icons and the maps only
  weighed the pack down. GUI textures have none either; blocks, particles, entities and the rest do.
- The `_n` and `_s` files are normal and specular maps in the [LabPBR 1.3](https://shaderlabs.org/wiki/LabPBR_Material_Standard)
  layout, so shader packs that support LabPBR can read them (see [Output files](configuration.md#output-files) for the
  channels). They are estimated from the textures and their names, not authored, so treat them as a good starting
  point. Without a shader pack they are ignored.
- 1024 px textures are heavy: the full pack is tens of gigabytes and its block atlas is larger than any GPU can stitch,
  so the game fails to load it. Build lighter copies instead of generating again:

  ```bash
  scripts/pack_resolutions.py                          # 512, 256, 128 and 64 px: output/packs/qwen21-<res>px(.zip)
  scripts/pack_resolutions.py --resolutions 256 --no-pbr   # lightest: no shader maps, folder qwen21-256px-lite
  ```

  Each copy scales every texture (animation strips keep whole frames and their `.mcmeta` frame size), keeps the `_n`/`_s`
  LabPBR maps so shader packs still work (`--no-pbr` drops them), writes optimised PNGs and zips the result. A second run skips what is already
  converted. Start with 256 or 128 px; 512 px is heavy on large modpacks.

## 6. Troubleshooting

**`Another qwen_resourcepack_batch run is already writing to ...` (with a pid).** A batch is still running on that
output folder. Wait for it or stop it. A lock left behind by a crashed or killed run is detected and removed
automatically, so a restart after a reboot just works.

**The batch waits forever at the start, or fails to connect.** ComfyUI is not reachable at `--api-url`. Start it
(installation, step 5) or fix the port. The batch waits up to 30 minutes for the API.

**`ComfyUI failed prompt` with a missing model or LoRA.** The filename passed to `--speed-lora` or `--category-lora`,
or named in the workflow, is not in `tools/ComfyUI/models/loras/`, or the GGUF/text-encoder/VAE files are missing.
Rerun `scripts/setup_models.sh` and check the LoRA names.

**Out of GPU memory.** Close other GPU programs and lower `--workers`. Training already uses fp8 and block swapping; on
smaller cards it may not fit.

**Blurry results.** Do not combine `--speed-lora` with a changed denoise; see the note in section 4. Without the speed
LoRA, use `--steps 12` or more.

**A texture comes out with invented details** (a medallion on a frame, an object instead of a surface). The fast model
sometimes does this on very small or abstract textures. Regenerate that texture without `--speed-lora` and with
`--steps 12`, or retrain the category LoRA with more examples.

**Cutout textures look wrong.** Cutouts that fill most of the tile, or where the model draws far less than the source
silhouette, automatically fall back to the source outline. A render whose drawing is tinted by the key colour is
redone once on another key. Very sparse 16 px sources (a few scattered pixels) remain hard, because the model invents
content the source does not have. The outer shape of the source is kept: a drawing that
leaves more than 20 % of the source empty is redone with the exact source outline, and block-model UV sheets always
use the source outline.

**Variants of one block look different.** Near-identical variants (sides, on/off states, levels) are harmonised at
the end of the batch so they share one drawing; see [Configuration](configuration.md). Growth stages differ too much
for that and only share the render seed, so their style can still vary from stage to stage. Item sequences
(`bow_pulling_0` to `_2`) reuse the first frame's drawing wherever their source is unchanged. If a specific texture still fails,
regenerate it with `--overwrite`; regenerate a whole item sequence together so its frames match.

**Compare against known-good textures.** To measure how close generated textures are to an expected pack, point
`--expected-reference-root` at that pack and add `--compare-expected`; each generated texture then gets an
`.expected_compare.json` next to it with edge, luminance, and colour similarity. For one texture:

```bash
python scripts/compare_expected_result.py --relative-path assets/minecraft/textures/block/stone.png \
  --reference-root texture --output-root output/resourcepack_1024x_pbr
```

## Reviewing the generated pack

`scripts/run_review.sh` opens a local review screen (Angular + PrimeNG, see `frontend/README.md`): a grid with each
source beside its generated texture, a larger comparison with a current-versus-candidate slider, and a button to draw a
texture again with another seed. A regeneration is saved as a candidate outside the pack and only replaces the texture
(and its PBR maps) when you accept it. GUI textures are only enlarged, so they have no seed to change.

## Known limitations

- Generation quality depends on the LoRAs and on how many reference-pack pairs you train on.
- GUI textures are upscaled, not restyled; entity atlases are restyled only with Qwen-Image-2.1, and fine details (faces) can be simplified or stay pixelated.
- Only Linux with an NVIDIA GPU has been exercised.
- Items and particles that are animated are still rendered frame by frame (with a shared seed), so subtle flicker is
  possible.

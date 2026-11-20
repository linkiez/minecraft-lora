import { Component, computed, inject, input, output } from '@angular/core';
import { Button } from 'primeng/button';
import { Tag } from 'primeng/tag';

import { ReviewApi } from './review-api';
import { CATEGORY_LABELS, TextureItem, textureLocation, textureName } from './texture';

/** Pixel size of the thumbnails the card asks the server for. */
export const THUMBNAIL_SIDE = 256;

/** One texture of the grid: the source beside the generated texture, with the review actions. */
@Component({
  selector: 'app-texture-card',
  imports: [Button, Tag],
  templateUrl: './texture-card.html',
  styleUrl: './texture-card.scss',
})
export class TextureCard {
  private readonly api = inject(ReviewApi);

  readonly item = input.required<TextureItem>();
  /** Changes after the texture is accepted, to bypass the browser cache. */
  readonly version = input(0);
  /** True while a regeneration of this texture is running. */
  readonly busy = input(false);

  readonly open = output<void>();
  readonly regenerate = output<void>();

  protected readonly name = computed(() => textureName(this.item().path));
  protected readonly location = computed(() => textureLocation(this.item().path));
  protected readonly categoryLabel = computed(() => CATEGORY_LABELS[this.item().category]);
  protected readonly generated = computed(() => this.item().status === 'generated');
  protected readonly candidateLabel = computed(() => {
    const count = this.item().candidates.length;
    return count === 1 ? '1 candidata' : `${count} candidatas`;
  });
  protected readonly sourceUrl = computed(() =>
    this.api.imageUrl('source', this.item().path, { max: THUMBNAIL_SIDE }),
  );
  protected readonly generatedUrl = computed(() =>
    this.api.imageUrl('generated', this.item().path, { max: THUMBNAIL_SIDE, version: this.version() }),
  );
  protected readonly side = THUMBNAIL_SIDE;
}

import { Component, computed, inject, input, linkedSignal, output, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { MessageService } from 'primeng/api';
import { Button } from 'primeng/button';
import { Dialog } from 'primeng/dialog';
import { ImageCompare } from 'primeng/imagecompare';
import { InputNumber } from 'primeng/inputnumber';
import { Observable } from 'rxjs';

import { ReviewApi } from './review-api';
import { TextureItem, textureLocation, textureName } from './texture';
import { errorMessage, TextureStore } from './texture-store';

/** Pixel size of the images in the detail dialog. */
const DETAIL_SIDE = 1024;
const TOAST_LIFE_MS = 5000;

/** Large comparison of a texture: source, current drawing and regenerated candidates, with a seed to try. */
@Component({
  selector: 'app-texture-detail',
  imports: [FormsModule, Dialog, Button, ImageCompare, InputNumber],
  templateUrl: './texture-detail.html',
  styleUrl: './texture-detail.scss',
})
export class TextureDetail {
  private readonly store = inject(TextureStore);
  private readonly api = inject(ReviewApi);
  private readonly messages = inject(MessageService);

  readonly item = input.required<TextureItem>();
  readonly closed = output<void>();

  /** Seed typed by the reviewer; empty means a random one. */
  protected readonly seedToTry = signal<number | null>(null);
  protected readonly busy = signal(false);
  /** The candidate on display: the newest one, until the reviewer picks another. */
  protected readonly selectedSeed = linkedSignal<number[], number | null>({
    source: () => this.item().candidates,
    computation: (candidates, previous) =>
      previous && previous.value !== null && candidates.includes(previous.value)
        ? previous.value
        : (candidates.at(-1) ?? null),
  });

  protected readonly name = computed(() => textureName(this.item().path));
  protected readonly location = computed(() => textureLocation(this.item().path));
  protected readonly generated = computed(() => this.item().status === 'generated');
  protected readonly sourceUrl = computed(() => this.api.imageUrl('source', this.item().path, { max: DETAIL_SIDE }));
  protected readonly currentUrl = computed(() =>
    this.api.imageUrl('generated', this.item().path, { max: DETAIL_SIDE, version: this.store.version(this.item().path) }),
  );
  protected readonly candidateUrl = computed(() => {
    const seed = this.selectedSeed();
    return seed === null ? null : this.api.imageUrl('candidate', this.item().path, { seed, max: DETAIL_SIDE });
  });

  protected regenerate(): void {
    const seed = this.seedToTry() ?? undefined;
    this.run(this.store.regenerate(this.item().path, seed), (used) => `Candidata gerada com a semente ${used}.`);
  }

  protected accept(seed: number): void {
    this.run(this.store.accept(this.item().path, seed), () => 'Candidata aceita: a textura do pack foi substituída.');
  }

  protected discard(seed: number): void {
    this.run(this.store.discard(this.item().path, seed), () => 'Candidata descartada.');
  }

  private run<T>(action: Observable<T>, success: (result: T) => string): void {
    this.busy.set(true);
    action.subscribe({
      next: (result) => {
        this.busy.set(false);
        this.messages.add({ severity: 'success', summary: 'Pronto', detail: success(result), life: TOAST_LIFE_MS });
      },
      error: (error: unknown) => {
        this.busy.set(false);
        this.messages.add({ severity: 'error', summary: 'Não foi possível concluir', detail: errorMessage(error) });
      },
    });
  }
}

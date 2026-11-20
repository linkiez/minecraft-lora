import { Component, computed, inject, signal } from '@angular/core';
import { MessageService } from 'primeng/api';
import { PaginatorState, Paginator } from 'primeng/paginator';
import { ProgressSpinner } from 'primeng/progressspinner';
import { Toast } from 'primeng/toast';

import { TextureItem } from './texture';
import { TextureCard } from './texture-card';
import { TextureDetail } from './texture-detail';
import { TextureFiltersBar } from './texture-filters';
import { errorMessage, TextureStore } from './texture-store';

const PAGE_SIZES = [12, 24, 48, 96];
const TOAST_LIFE_MS = 5000;

/** Review screen: filters, a grid of source-versus-generated cards and the detail dialog. */
@Component({
  selector: 'app-root',
  imports: [TextureFiltersBar, TextureCard, TextureDetail, Paginator, ProgressSpinner, Toast],
  templateUrl: './app.html',
  styleUrl: './app.scss',
})
export class App {
  protected readonly store = inject(TextureStore);
  private readonly messages = inject(MessageService);

  protected readonly pageSizes = PAGE_SIZES;
  /** Paths being regenerated from the grid right now. */
  protected readonly busy = signal<ReadonlySet<string>>(new Set());
  private readonly detailPath = signal<string | null>(null);
  protected readonly detail = computed<TextureItem | null>(
    () => this.store.items().find((item) => item.path === this.detailPath()) ?? null,
  );

  constructor() {
    this.store.load();
  }

  protected changePage(state: PaginatorState): void {
    this.store.setPage((state.page ?? 0) + 1, state.rows ?? this.store.pageSize());
  }

  protected open(item: TextureItem): void {
    this.detailPath.set(item.path);
  }

  protected close(): void {
    this.detailPath.set(null);
  }

  /** Draws the texture again with a random seed and opens the comparison with the new candidate. */
  protected regenerate(item: TextureItem): void {
    this.busy.update((paths) => new Set(paths).add(item.path));
    this.store.regenerate(item.path).subscribe({
      next: (seed) => {
        this.finish(item.path);
        this.messages.add({ severity: 'success', summary: 'Pronto', detail: `Candidata gerada com a semente ${seed}.`, life: TOAST_LIFE_MS });
        this.open(item);
      },
      error: (error: unknown) => {
        this.finish(item.path);
        this.messages.add({ severity: 'error', summary: 'Não foi possível regenerar', detail: errorMessage(error) });
      },
    });
  }

  private finish(path: string): void {
    this.busy.update((paths) => {
      const rest = new Set(paths);
      rest.delete(path);
      return rest;
    });
  }
}

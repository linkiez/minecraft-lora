import { HttpErrorResponse } from '@angular/common/http';
import { computed, inject, Service, signal } from '@angular/core';
import { Observable, tap } from 'rxjs';

import { ReviewApi } from './review-api';
import { NO_FILTERS, TextureFilters, TextureItem } from './texture';

/** Textures fetched per request while scrolling. */
export const PAGE_SIZE = 48;

/** Readable message of a failed API call (the server answers ``{"error": ...}``). */
export function errorMessage(error: unknown): string {
  if (error instanceof HttpErrorResponse) {
    return error.error?.error ?? error.message;
  }
  return error instanceof Error ? error.message : String(error);
}

/** State of the review screen: filters, the textures loaded so far (infinite scroll) and the per-texture review actions. */
@Service()
export class TextureStore {
  private readonly api = inject(ReviewApi);
  private requestId = 0;

  readonly filters = signal<TextureFilters>(NO_FILTERS);
  /** Last page fetched; the next scroll step asks for ``page + 1``. */
  readonly page = signal(0);
  readonly items = signal<TextureItem[]>([]);
  readonly total = signal(0);
  readonly loading = signal(false);
  readonly error = signal<string | null>(null);
  /** Bumped when a texture is accepted, so the browser reloads its picture. */
  private readonly versions = signal<Record<string, number>>({});

  readonly hasMore = computed(() => this.items().length < this.total());

  /** Starts over from the first page with the current filters. */
  load(): void {
    this.items.set([]);
    this.total.set(0);
    this.page.set(0);
    this.fetch(1);
  }

  /** Appends the next page; does nothing while a request is running, after an error or when everything is loaded. */
  loadMore(): void {
    if (!this.loading() && !this.error() && this.hasMore()) {
      this.fetch(this.page() + 1);
    }
  }

  /** Tries again after a failed request. */
  retry(): void {
    this.error.set(null);
    if (this.page() === 0) {
      this.load();
    } else {
      this.loadMore();
    }
  }

  setFilters(change: Partial<TextureFilters>): void {
    this.filters.update((current) => ({ ...current, ...change }));
    this.load();
  }

  private fetch(page: number): void {
    const request = ++this.requestId;
    this.loading.set(true);
    this.api.list(this.filters(), page, PAGE_SIZE).subscribe({
      next: (result) => {
        if (request === this.requestId) {
          const known = new Set(this.items().map((item) => item.path));
          this.items.update((items) => [...items, ...result.items.filter((item) => !known.has(item.path))]);
          this.total.set(result.total);
          this.page.set(page);
          this.error.set(null);
          this.loading.set(false);
        }
      },
      error: (error: unknown) => {
        if (request === this.requestId) {
          this.error.set(errorMessage(error));
          this.loading.set(false);
        }
      },
    });
  }

  version(path: string): number {
    return this.versions()[path] ?? 0;
  }

  regenerate(path: string, seed?: number): Observable<number> {
    return new Observable<number>((subscriber) =>
      this.api.regenerate(path, seed).subscribe({
        next: ({ seed: used }) => {
          this.patch(path, (item) => ({ ...item, candidates: [...item.candidates, used] }));
          subscriber.next(used);
          subscriber.complete();
        },
        error: (error: unknown) => subscriber.error(error),
      }),
    );
  }

  accept(path: string, seed: number): Observable<{ ok: boolean }> {
    return this.api.accept(path, seed).pipe(
      tap(() => {
        this.patch(path, (item) => ({ ...item, status: 'generated', candidates: [] }));
        this.versions.update((all) => ({ ...all, [path]: (all[path] ?? 0) + 1 }));
      }),
    );
  }

  discard(path: string, seed: number): Observable<{ ok: boolean }> {
    return this.api
      .discard(path, seed)
      .pipe(tap(() => this.patch(path, (item) => ({ ...item, candidates: item.candidates.filter((s) => s !== seed) }))));
  }

  private patch(path: string, change: (item: TextureItem) => TextureItem): void {
    this.items.update((items) => items.map((item) => (item.path === path ? change(item) : item)));
  }
}

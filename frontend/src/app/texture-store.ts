import { HttpErrorResponse } from '@angular/common/http';
import { computed, inject, Service, signal } from '@angular/core';
import { Observable, tap } from 'rxjs';

import { ReviewApi } from './review-api';
import { NO_FILTERS, TextureFilters, TextureItem, TexturePage } from './texture';

export const DEFAULT_PAGE_SIZE = 24;

/** Readable message of a failed API call (the server answers ``{"error": ...}``). */
export function errorMessage(error: unknown): string {
  if (error instanceof HttpErrorResponse) {
    return error.error?.error ?? error.message;
  }
  return error instanceof Error ? error.message : String(error);
}

/** State of the review screen: filters, the current page and the per-texture review actions. */
@Service()
export class TextureStore {
  private readonly api = inject(ReviewApi);
  private requestId = 0;

  readonly filters = signal<TextureFilters>(NO_FILTERS);
  readonly page = signal(1);
  readonly pageSize = signal(DEFAULT_PAGE_SIZE);
  readonly result = signal<TexturePage | null>(null);
  readonly loading = signal(false);
  readonly error = signal<string | null>(null);
  /** Bumped when a texture is accepted, so the browser reloads its picture. */
  private readonly versions = signal<Record<string, number>>({});

  readonly items = computed(() => this.result()?.items ?? []);
  readonly total = computed(() => this.result()?.total ?? 0);
  readonly first = computed(() => (this.page() - 1) * this.pageSize());

  load(): void {
    const request = ++this.requestId;
    this.loading.set(true);
    this.api.list(this.filters(), this.page(), this.pageSize()).subscribe({
      next: (result) => {
        if (request === this.requestId) {
          this.result.set(result);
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

  setFilters(change: Partial<TextureFilters>): void {
    this.filters.update((current) => ({ ...current, ...change }));
    this.page.set(1);
    this.load();
  }

  setPage(page: number, size: number = this.pageSize()): void {
    this.page.set(page);
    this.pageSize.set(size);
    this.load();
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
    this.result.update((result) =>
      result ? { ...result, items: result.items.map((item) => (item.path === path ? change(item) : item)) } : result,
    );
  }
}

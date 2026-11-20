import { HttpClient, HttpParams } from '@angular/common/http';
import { inject, Service } from '@angular/core';
import { Observable } from 'rxjs';

import { ImageKind, TextureFilters, TexturePage } from './texture';

export interface ImageOptions {
  seed?: number;
  /** Longest side in pixels the server should shrink the image to. */
  max?: number;
  /** Changes after a texture is accepted so the browser does not show the old picture. */
  version?: number;
}

/** Client of the local review API (``scripts/review_server.py``). */
@Service()
export class ReviewApi {
  private readonly http = inject(HttpClient);

  list(filters: TextureFilters, page: number, size: number): Observable<TexturePage> {
    let params = new HttpParams().set('page', page).set('size', size);
    for (const key of ['category', 'status', 'search'] as const) {
      if (filters[key]) {
        params = params.set(key, filters[key]);
      }
    }
    return this.http.get<TexturePage>('/api/textures', { params });
  }

  imageUrl(kind: ImageKind, path: string, options: ImageOptions = {}): string {
    const params = new URLSearchParams({ path });
    if (options.seed !== undefined) {
      params.set('seed', String(options.seed));
    }
    if (options.max !== undefined) {
      params.set('max', String(options.max));
    }
    if (options.version) {
      params.set('v', String(options.version));
    }
    return `/api/image/${kind}?${params.toString()}`;
  }

  /** Draws the texture again; without a seed the server picks a random one. Returns the seed used. */
  regenerate(path: string, seed?: number): Observable<{ seed: number }> {
    return this.http.post<{ seed: number }>('/api/regenerate', { path, seed: seed ?? null });
  }

  accept(path: string, seed: number): Observable<{ ok: boolean }> {
    return this.http.post<{ ok: boolean }>('/api/accept', { path, seed });
  }

  discard(path: string, seed: number): Observable<{ ok: boolean }> {
    return this.http.post<{ ok: boolean }>('/api/discard', { path, seed });
  }
}

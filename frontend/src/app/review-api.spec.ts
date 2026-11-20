import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { describe, expect, it } from 'vitest';

import { ReviewApi } from './review-api';
import { NO_FILTERS } from './texture';

function setup() {
  TestBed.configureTestingModule({ providers: [provideHttpClient(), provideHttpClientTesting()] });
  return { api: TestBed.inject(ReviewApi), http: TestBed.inject(HttpTestingController) };
}

describe('ReviewApi', () => {
  it('lists with the page and only the filters that are set', () => {
    const { api, http } = setup();

    api.list({ ...NO_FILTERS, category: 'item', search: 'gem' }, 2, 24).subscribe();

    const request = http.expectOne((r) => r.url === '/api/textures');
    expect(request.request.params.get('category')).toBe('item');
    expect(request.request.params.get('search')).toBe('gem');
    expect(request.request.params.get('page')).toBe('2');
    expect(request.request.params.has('status')).toBe(false);
  });

  it('builds image urls with the optional seed, size and cache version', () => {
    const { api } = setup();

    expect(api.imageUrl('source', 'a/b.png')).toBe('/api/image/source?path=a%2Fb.png');
    expect(api.imageUrl('candidate', 'a/b.png', { seed: 7, max: 256, version: 3 })).toBe(
      '/api/image/candidate?path=a%2Fb.png&seed=7&max=256&v=3',
    );
  });

  it('regenerates with a null seed when none is given', () => {
    const { api, http } = setup();

    api.regenerate('a/b.png').subscribe();
    api.regenerate('a/b.png', 5).subscribe();

    const [first, second] = http.match('/api/regenerate');
    expect(first.request.body).toEqual({ path: 'a/b.png', seed: null });
    expect(second.request.body).toEqual({ path: 'a/b.png', seed: 5 });
  });

  it('accepts and discards a candidate by seed', () => {
    const { api, http } = setup();

    api.accept('a/b.png', 5).subscribe();
    api.discard('a/b.png', 6).subscribe();

    expect(http.expectOne('/api/accept').request.body).toEqual({ path: 'a/b.png', seed: 5 });
    expect(http.expectOne('/api/discard').request.body).toEqual({ path: 'a/b.png', seed: 6 });
  });
});

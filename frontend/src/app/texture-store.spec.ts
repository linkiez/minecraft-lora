import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { describe, expect, it } from 'vitest';

import { TextureItem, TexturePage } from './texture';
import { TextureStore } from './texture-store';

const GEM: TextureItem = {
  path: 'assets/mod/textures/item/gem.png',
  category: 'item',
  status: 'pending',
  regenerable: true,
  candidates: [],
};

function page(items: TextureItem[], total = items.length): TexturePage {
  return { total, page: 1, size: 24, items };
}

function setup() {
  TestBed.configureTestingModule({ providers: [provideHttpClient(), provideHttpClientTesting()] });
  const store = TestBed.inject(TextureStore);
  const http = TestBed.inject(HttpTestingController);
  const flushList = (items: TextureItem[]) => http.expectOne((r) => r.url === '/api/textures').flush(page(items));
  return { store, http, flushList };
}

describe('TextureStore', () => {
  it('loads a page and exposes its items and total', () => {
    const { store, flushList } = setup();

    store.load();
    expect(store.loading()).toBe(true);
    flushList([GEM]);

    expect(store.items()).toEqual([GEM]);
    expect(store.total()).toBe(1);
    expect(store.loading()).toBe(false);
  });

  it('goes back to the first page when a filter changes', () => {
    const { store, http, flushList } = setup();
    store.setPage(3, 24);
    flushList([]);

    store.setFilters({ category: 'block' });

    const request = http.expectOne((r) => r.url === '/api/textures');
    expect(request.request.params.get('page')).toBe('1');
    expect(request.request.params.get('category')).toBe('block');
    request.flush(page([]));
  });

  it('ignores a response that arrives after a newer request', () => {
    const { store, http } = setup();

    store.setFilters({ search: 'a' });
    store.setFilters({ search: 'ab' });
    const [stale, current] = http.match((r) => r.url === '/api/textures');
    current.flush(page([{ ...GEM, path: 'current.png' }]));
    stale.flush(page([{ ...GEM, path: 'stale.png' }]));

    expect(store.items().map((item) => item.path)).toEqual(['current.png']);
  });

  it('keeps the error message when loading fails', () => {
    const { store, http } = setup();

    store.load();
    http.expectOne((r) => r.url === '/api/textures').flush({ error: 'sem servidor' }, { status: 500, statusText: 'x' });

    expect(store.error()).toContain('sem servidor');
    expect(store.loading()).toBe(false);
  });

  it('adds a candidate seed to the item after regenerating', () => {
    const { store, http, flushList } = setup();
    store.load();
    flushList([GEM]);
    let seed = 0;

    store.regenerate(GEM.path, 12).subscribe((value) => (seed = value));
    http.expectOne('/api/regenerate').flush({ seed: 12 });

    expect(seed).toBe(12);
    expect(store.items()[0].candidates).toEqual([12]);
  });

  it('marks the texture generated, clears its candidates and bumps the image version on accept', () => {
    const { store, http, flushList } = setup();
    store.load();
    flushList([{ ...GEM, candidates: [4, 5] }]);

    store.accept(GEM.path, 5).subscribe();
    http.expectOne('/api/accept').flush({ ok: true });

    expect(store.items()[0]).toMatchObject({ status: 'generated', candidates: [] });
    expect(store.version(GEM.path)).toBe(1);
  });

  it('removes only the discarded seed', () => {
    const { store, http, flushList } = setup();
    store.load();
    flushList([{ ...GEM, candidates: [4, 5] }]);

    store.discard(GEM.path, 4).subscribe();
    http.expectOne('/api/discard').flush({ ok: true });

    expect(store.items()[0].candidates).toEqual([5]);
  });
});

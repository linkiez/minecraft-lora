import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { MessageService } from 'primeng/api';
import { describe, expect, it } from 'vitest';

import { App } from './app';
import { TextureItem } from './texture';

const ITEMS: TextureItem[] = [
  { path: 'assets/mod/textures/item/gem.png', category: 'item', status: 'generated', regenerable: true, candidates: [] },
  { path: 'assets/mod/textures/block/stone.png', category: 'block', status: 'pending', regenerable: true, candidates: [3] },
];

function setup() {
  TestBed.configureTestingModule({
    imports: [App],
    providers: [provideHttpClient(), provideHttpClientTesting(), MessageService],
  });
  const http = TestBed.inject(HttpTestingController);
  const fixture = TestBed.createComponent(App);
  fixture.detectChanges();
  http.expectOne((r) => r.url === '/api/textures').flush({ total: 2, page: 1, size: 48, items: ITEMS });
  fixture.detectChanges();
  return { fixture, http, element: fixture.nativeElement as HTMLElement };
}

describe('App', () => {
  it('shows one card per texture with the source beside the generated image', () => {
    const { element } = setup();

    const cards = element.querySelectorAll('app-texture-card');
    expect(cards.length).toBe(2);
    expect(cards[0].querySelector('.name')?.textContent).toContain('gem.png');
    expect(cards[0].querySelectorAll('img').length).toBe(2);
    expect(cards[1].textContent).toContain('Ainda não gerada');
    expect(cards[1].textContent).toContain('1 candidata');
  });

  it('opens the comparison of a texture from its card', () => {
    const { fixture, element } = setup();

    (element.querySelectorAll('app-texture-card')[1].querySelectorAll('button')[0] as HTMLButtonElement).click();
    fixture.detectChanges();

    expect(element.querySelector('app-texture-detail')).not.toBeNull();
    expect(document.body.textContent).toContain('Semente 3');
  });

  it('regenerates from a card with a random seed and shows the new candidate', () => {
    const { fixture, http, element } = setup();

    (element.querySelectorAll('app-texture-card')[0].querySelectorAll('button')[1] as HTMLButtonElement).click();
    const request = http.expectOne('/api/regenerate');
    expect(request.request.body).toEqual({ path: ITEMS[0].path, seed: null });
    request.flush({ seed: 21 });
    fixture.detectChanges();

    expect(element.querySelectorAll('app-texture-card')[0].textContent).toContain('1 candidata');
  });
});

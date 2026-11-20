import { Component } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { InView } from './in-view';

type Callback = (entries: { isIntersecting: boolean }[]) => void;

let callback: Callback;
const disconnect = vi.fn();

@Component({ imports: [InView], template: '<div appInView (inView)="hits = hits + 1"></div>' })
class Host {
  hits = 0;
}

describe('InView', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'IntersectionObserver',
      class {
        constructor(handler: Callback) {
          callback = handler;
        }
        observe(): void {}
        disconnect = disconnect;
      },
    );
  });

  afterEach(() => vi.unstubAllGlobals());

  it('emits when the element intersects the viewport and ignores when it does not', async () => {
    const fixture = TestBed.createComponent(Host);
    await fixture.whenStable();

    callback([{ isIntersecting: false }]);
    expect(fixture.componentInstance.hits).toBe(0);
    callback([{ isIntersecting: true }]);
    expect(fixture.componentInstance.hits).toBe(1);
  });

  it('stops observing when destroyed', async () => {
    const fixture = TestBed.createComponent(Host);
    await fixture.whenStable();

    fixture.destroy();

    expect(disconnect).toHaveBeenCalled();
  });
});

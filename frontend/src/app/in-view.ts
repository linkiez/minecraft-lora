import { Directive, ElementRef, afterNextRender, inject, output, DestroyRef } from '@angular/core';

/** Distance below the viewport at which the next page starts loading, so it is ready before the user gets there. */
const LOOKAHEAD = '600px';

/**
 * Emits ``inView`` when the host element enters (or is already inside) the viewport plus a look-ahead margin.
 * It is the trigger of the infinite scroll: render the host only while there is more to load, and the event fires
 * again each time the element is recreated.
 */
@Directive({ selector: '[appInView]' })
export class InView {
  readonly inView = output<void>();

  constructor() {
    const element = inject<ElementRef<HTMLElement>>(ElementRef).nativeElement;
    const destroyRef = inject(DestroyRef);
    afterNextRender(() => {
      if (typeof IntersectionObserver === 'undefined') {
        return;
      }
      const observer = new IntersectionObserver(
        (entries) => {
          if (entries.some((entry) => entry.isIntersecting)) {
            this.inView.emit();
          }
        },
        { rootMargin: LOOKAHEAD },
      );
      observer.observe(element);
      destroyRef.onDestroy(() => observer.disconnect());
    });
  }
}

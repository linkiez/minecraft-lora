import { Component, input, output } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { FormsModule } from '@angular/forms';
import { IconField } from 'primeng/iconfield';
import { InputIcon } from 'primeng/inputicon';
import { InputText } from 'primeng/inputtext';
import { Select } from 'primeng/select';
import { debounceTime, distinctUntilChanged, Subject } from 'rxjs';

import { CATEGORY_LABELS, Category, TextureFilters, TextureStatus } from './texture';

const SEARCH_DEBOUNCE_MS = 300;

interface Option<T> {
  label: string;
  value: T;
}

/** Category, status and name filters of the grid. */
@Component({
  selector: 'app-texture-filters',
  imports: [FormsModule, Select, InputText, IconField, InputIcon],
  templateUrl: './texture-filters.html',
  styleUrl: './texture-filters.scss',
})
export class TextureFiltersBar {
  readonly filters = input.required<TextureFilters>();
  readonly changed = output<Partial<TextureFilters>>();

  protected readonly categories: Option<Category | ''>[] = [
    { label: 'Todas', value: '' },
    ...(Object.keys(CATEGORY_LABELS) as Category[]).map((value) => ({ label: CATEGORY_LABELS[value], value })),
  ];
  protected readonly statuses: Option<TextureStatus | ''>[] = [
    { label: 'Todas', value: '' },
    { label: 'Geradas', value: 'generated' },
    { label: 'Pendentes', value: 'pending' },
  ];

  private readonly typed = new Subject<string>();

  constructor() {
    this.typed
      .pipe(debounceTime(SEARCH_DEBOUNCE_MS), distinctUntilChanged(), takeUntilDestroyed())
      .subscribe((search) => this.changed.emit({ search }));
  }

  protected onSearch(event: Event): void {
    this.typed.next((event.target as HTMLInputElement).value.trim());
  }
}

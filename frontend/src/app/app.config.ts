import { provideHttpClient } from '@angular/common/http';
import { ApplicationConfig, provideBrowserGlobalErrorListeners } from '@angular/core';
import Aura from '@primeuix/themes/aura';
import { MessageService, Translation } from 'primeng/api';
import { providePrimeNG } from 'primeng/config';

import { readLicenseKey } from './license';

/** Portuguese labels for the PrimeNG components used by the app (paginator, dialog and select announcements). */
const PORTUGUESE: Translation = {
  emptyMessage: 'Nenhuma opção',
  emptyFilterMessage: 'Nenhum resultado',
  aria: {
    close: 'Fechar',
    pageLabel: 'Página {page}',
    firstPageLabel: 'Primeira página',
    prevPageLabel: 'Página anterior',
    previousPageLabel: 'Página anterior',
    nextPageLabel: 'Próxima página',
    lastPageLabel: 'Última página',
    rowsPerPageLabel: 'Itens por página',
    jumpToPageDropdownLabel: 'Ir para a página',
    jumpToPageInputLabel: 'Ir para a página',
  },
};

export const appConfig: ApplicationConfig = {
  providers: [
    provideBrowserGlobalErrorListeners(),
    provideHttpClient(),
    MessageService,
    providePrimeNG({
      theme: { preset: Aura, options: { darkModeSelector: 'system' } },
      translation: PORTUGUESE,
      license: readLicenseKey(),
    }),
  ],
};

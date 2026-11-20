/** ``localStorage`` entry holding the PrimeUI license key (https://primeui.dev/licenses). */
export const LICENSE_STORAGE_KEY = 'primeui-license';

/**
 * The PrimeUI license key kept in the browser, or undefined.
 *
 * PrimeNG 22 shows a notice without a key. The key is the user's, so it is read from the browser instead of being
 * committed to the repository: ``localStorage.setItem('primeui-license', '<key>')`` once, then reload.
 */
export function readLicenseKey(storage: Pick<Storage, 'getItem'> | undefined = globalThis.localStorage): string | undefined {
  try {
    return storage?.getItem(LICENSE_STORAGE_KEY)?.trim() || undefined;
  } catch {
    return undefined; // private windows or blocked site data
  }
}

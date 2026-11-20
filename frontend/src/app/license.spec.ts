import { describe, expect, it } from 'vitest';

import { LICENSE_STORAGE_KEY, readLicenseKey } from './license';

function storage(values: Record<string, string>): Pick<Storage, 'getItem'> {
  return { getItem: (key) => values[key] ?? null };
}

describe('readLicenseKey', () => {
  it('returns the stored key without surrounding spaces', () => {
    expect(readLicenseKey(storage({ [LICENSE_STORAGE_KEY]: '  abc.def  ' }))).toBe('abc.def');
  });

  it('returns undefined when no key is stored or it is blank', () => {
    expect(readLicenseKey(storage({}))).toBeUndefined();
    expect(readLicenseKey(storage({ [LICENSE_STORAGE_KEY]: '   ' }))).toBeUndefined();
  });

  it('returns undefined when the storage is unavailable', () => {
    const blocked = {
      getItem: () => {
        throw new Error('blocked');
      },
    };

    expect(readLicenseKey(blocked)).toBeUndefined();
  });
});

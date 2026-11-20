/** Review categories: the generation categories plus ``gui`` (interface graphics, only enlarged). */
export type Category = 'block' | 'item' | 'particle' | 'entity' | 'environment' | 'texture' | 'gui';

export type TextureStatus = 'generated' | 'pending';

/** Which image of a texture the API serves. */
export type ImageKind = 'source' | 'generated' | 'candidate';

export interface TextureItem {
  /** Path inside the pack, e.g. ``assets/mod/textures/item/gem.png``. */
  path: string;
  category: Category;
  status: TextureStatus;
  /** False for GUI textures: they are enlarged, not drawn by the model, so a seed changes nothing. */
  regenerable: boolean;
  /** Seeds that have a regenerated candidate waiting for review. */
  candidates: number[];
}

export interface TexturePage {
  total: number;
  page: number;
  size: number;
  items: TextureItem[];
}

export interface TextureFilters {
  category: Category | '';
  status: TextureStatus | '';
  search: string;
}

export const NO_FILTERS: TextureFilters = { category: '', status: '', search: '' };

export const CATEGORY_LABELS: Record<Category, string> = {
  block: 'Bloco',
  item: 'Item',
  particle: 'Partícula',
  entity: 'Entidade',
  environment: 'Ambiente',
  texture: 'Outras',
  gui: 'Interface',
};

/** File name without folders, e.g. ``gem.png``. */
export function textureName(path: string): string {
  return path.slice(path.lastIndexOf('/') + 1);
}

/** Mod and folders of a pack path, e.g. ``mod · item``. */
export function textureLocation(path: string): string {
  const parts = path.split('/');
  const textures = parts.indexOf('textures');
  const mod = parts[1] ?? '';
  const folders = textures >= 0 ? parts.slice(textures + 1, -1) : [];
  return [mod, ...folders].join(' · ');
}

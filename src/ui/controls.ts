/** Tiny DOM helpers for the control panel. */

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Partial<HTMLElementTagNameMap[K]> & { class?: string } = {},
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  const { class: cls, ...rest } = props;
  if (cls) e.className = cls;
  Object.assign(e, rest);
  for (const c of children) e.append(c);
  return e;
}

export function section(parent: HTMLElement, title: string, open = true): HTMLElement {
  const d = el('details', { open });
  d.append(el('summary', {}, title));
  const body = el('div', { class: 'section' });
  d.append(body);
  parent.append(d);
  return body;
}

export interface Slider {
  input: HTMLInputElement;
  value(): number;
  set(v: number): void;
}

export function slider(
  parent: HTMLElement,
  label: string,
  opts: { min: number; max: number; step: number; value: number; format?: (v: number) => string; title?: string },
  onInput: (v: number) => void,
): Slider {
  const fmt = opts.format ?? ((v: number) => String(v));
  const out = el('output', {}, fmt(opts.value));
  const input = el('input', {
    type: 'range',
    min: String(opts.min),
    max: String(opts.max),
    step: String(opts.step),
    value: String(opts.value),
  });
  input.addEventListener('input', () => {
    out.textContent = fmt(input.valueAsNumber);
    onInput(input.valueAsNumber);
  });
  const row = el('label', { class: 'row', title: opts.title ?? '' }, el('span', {}, label), input, out);
  parent.append(row);
  return {
    input,
    value: () => input.valueAsNumber,
    set: (v: number) => {
      input.value = String(v);
      out.textContent = fmt(input.valueAsNumber);
    },
  };
}

export function numberField(
  parent: HTMLElement,
  label: string,
  opts: { min: number; max: number; step: number; value: number; title?: string },
): HTMLInputElement {
  const input = el('input', {
    type: 'number',
    min: String(opts.min),
    max: String(opts.max),
    step: String(opts.step),
    value: String(opts.value),
  });
  parent.append(el('label', { class: 'row', title: opts.title ?? '' }, el('span', {}, label), input));
  return input;
}

export function select<T extends string>(
  parent: HTMLElement,
  label: string,
  options: { value: T; label: string }[],
  value: T,
  onChange: (v: T) => void,
): HTMLSelectElement {
  const s = el('select');
  for (const o of options) s.append(el('option', { value: o.value }, o.label));
  s.value = value;
  s.addEventListener('change', () => onChange(s.value as T));
  parent.append(el('label', { class: 'row' }, el('span', {}, label), s));
  return s;
}

export function checkbox(parent: HTMLElement, label: string, value: boolean, onChange: (v: boolean) => void): HTMLInputElement {
  const c = el('input', { type: 'checkbox', checked: value });
  c.addEventListener('change', () => onChange(c.checked));
  parent.append(el('label', { class: 'check' }, c, el('span', {}, label)));
  return c;
}

export function button(parent: HTMLElement, label: string, onClick: () => void, title = ''): HTMLButtonElement {
  const b = el('button', { type: 'button', title }, label);
  b.addEventListener('click', onClick);
  parent.append(b);
  return b;
}

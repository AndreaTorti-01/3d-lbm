/** Minimal line chart of the force coefficients over time (replaces dragLift.py). */

export interface ChartSeries {
  label: string;
  color: string;
}

export class ForceChart {
  private readonly ctx: CanvasRenderingContext2D;
  private steps: number[] = [];
  private values: number[][];
  private readonly maxPoints = 600;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly series: ChartSeries[],
  ) {
    this.ctx = canvas.getContext('2d')!;
    this.values = series.map(() => []);
  }

  clear(): void {
    this.steps = [];
    this.values = this.series.map(() => []);
    this.draw();
  }

  push(step: number, vals: number[]): void {
    this.steps.push(step);
    vals.forEach((v, i) => this.values[i].push(v));
    if (this.steps.length > this.maxPoints) {
      // Halve the resolution of the history instead of dropping old samples.
      this.steps = this.steps.filter((_, i) => i % 2 === 0);
      this.values = this.values.map((s) => s.filter((_, i) => i % 2 === 0));
    }
    this.draw();
  }

  latest(): number[] | null {
    return this.steps.length ? this.values.map((s) => s[s.length - 1]) : null;
  }

  draw(): void {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(this.canvas.clientWidth * dpr);
    const h = Math.round(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    const c = this.ctx;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const cw = this.canvas.clientWidth;
    const ch = this.canvas.clientHeight;
    c.clearRect(0, 0, cw, ch);
    const padL = 40, padR = 8, padT = 18, padB = 18;
    const n = this.steps.length;
    c.font = '11px system-ui, sans-serif';
    c.fillStyle = '#9aa4b2';
    if (n < 2) {
      c.fillText('force coefficients appear once the flow hits the obstacle', padL, ch / 2);
      return;
    }
    // Robust range: ignore the first 10% (start-up transient) when it is long enough.
    const from = n > 40 ? Math.floor(n * 0.1) : 0;
    let lo = Infinity, hi = -Infinity;
    for (const s of this.values)
      for (let i = from; i < n; i++)
        if (Number.isFinite(s[i])) {
          lo = Math.min(lo, s[i]);
          hi = Math.max(hi, s[i]);
        }
    if (!Number.isFinite(lo)) return;
    lo = Math.min(lo, 0);
    hi = Math.max(hi, 0);
    const pad = (hi - lo) * 0.08 || 0.1;
    lo -= pad;
    hi += pad;
    const x0 = this.steps[0], x1 = this.steps[n - 1];
    const X = (s: number) => padL + ((s - x0) / Math.max(1, x1 - x0)) * (cw - padL - padR);
    const Y = (v: number) => padT + (1 - (v - lo) / (hi - lo)) * (ch - padT - padB);
    c.strokeStyle = 'rgba(255,255,255,0.15)';
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(padL, Y(0));
    c.lineTo(cw - padR, Y(0));
    c.stroke();
    c.fillText(hi.toFixed(2), 4, padT + 4);
    c.fillText(lo.toFixed(2), 4, ch - padB);
    c.fillText(`step ${x1}`, cw - padR - 70, ch - 4);
    this.series.forEach((s, k) => {
      c.strokeStyle = s.color;
      c.lineWidth = 1.5;
      c.beginPath();
      for (let i = 0; i < n; i++) {
        const v = Math.max(lo, Math.min(hi, this.values[k][i]));
        if (i === 0) c.moveTo(X(this.steps[i]), Y(v));
        else c.lineTo(X(this.steps[i]), Y(v));
      }
      c.stroke();
      const last = this.values[k][n - 1];
      c.fillStyle = s.color;
      c.fillText(`${s.label} ${Number.isFinite(last) ? last.toFixed(3) : '—'}`, padL + k * 82, 12);
    });
  }
}

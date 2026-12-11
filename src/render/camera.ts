/** Orbit camera: drag to rotate, right-drag / shift-drag to pan, wheel or pinch to zoom. */
import { mat4, vec3, type Mat4, type Vec3 } from 'wgpu-matrix';

export class OrbitCamera {
  yaw = -0.55;
  pitch = 0.35;
  distance = 1.9;
  target: Vec3 = vec3.create(0, 0, 0);
  fovY = (40 * Math.PI) / 180;
  /** Increases whenever the view changes; lets the caller skip redundant work. */
  version = 0;

  private pointers = new Map<number, { x: number; y: number }>();
  private pinchDist = 0;

  constructor(private readonly el: HTMLElement) {
    el.addEventListener('pointerdown', this.onDown);
    el.addEventListener('pointermove', this.onMove);
    el.addEventListener('pointerup', this.onUp);
    el.addEventListener('pointercancel', this.onUp);
    el.addEventListener('wheel', this.onWheel, { passive: false });
    el.addEventListener('contextmenu', (e) => e.preventDefault());
  }

  eye(): Vec3 {
    const cp = Math.cos(this.pitch);
    return vec3.add(
      this.target,
      vec3.create(
        this.distance * cp * Math.sin(this.yaw),
        this.distance * Math.sin(this.pitch),
        this.distance * cp * Math.cos(this.yaw),
      ),
    );
  }

  /**
   * @param shiftX horizontal shift of the image centre in NDC units, used to
   *   centre the scene in the part of the window not covered by the panel.
   */
  viewProj(aspect: number, shiftX = 0): { viewProj: Mat4; invViewProj: Mat4; eye: Vec3 } {
    const eye = this.eye();
    const view = mat4.lookAt(eye, this.target, [0, 1, 0]);
    const proj = mat4.perspective(this.fovY, aspect, 0.01, 20);
    const shifted = mat4.multiply(mat4.translation([shiftX, 0, 0]), proj);
    const viewProj = mat4.multiply(shifted, view);
    return { viewProj, invViewProj: mat4.inverse(viewProj), eye };
  }

  private changed() {
    this.version++;
  }

  private onDown = (e: PointerEvent) => {
    this.el.setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (this.pointers.size === 2) this.pinchDist = this.currentPinch();
  };

  private onUp = (e: PointerEvent) => {
    this.pointers.delete(e.pointerId);
  };

  private currentPinch(): number {
    const [a, b] = [...this.pointers.values()];
    return Math.hypot(a.x - b.x, a.y - b.y);
  }

  private onMove = (e: PointerEvent) => {
    const prev = this.pointers.get(e.pointerId);
    if (!prev) return;
    const dx = e.clientX - prev.x;
    const dy = e.clientY - prev.y;
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (this.pointers.size === 2) {
      const d = this.currentPinch();
      if (this.pinchDist > 0) this.zoom(this.pinchDist / d);
      this.pinchDist = d;
      return;
    }
    if (e.buttons & 2 || e.shiftKey) this.pan(dx, dy);
    else {
      this.yaw -= dx * 0.006;
      this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + dy * 0.006));
      this.changed();
    }
  };

  private onWheel = (e: WheelEvent) => {
    e.preventDefault();
    this.zoom(Math.exp(e.deltaY * 0.0012));
  };

  private zoom(factor: number) {
    this.distance = Math.max(0.3, Math.min(8, this.distance * factor));
    this.changed();
  }

  private pan(dx: number, dy: number) {
    const s = (this.distance * Math.tan(this.fovY / 2) * 2) / this.el.clientHeight;
    const right = vec3.create(Math.cos(this.yaw), 0, -Math.sin(this.yaw));
    const fwd = vec3.normalize(vec3.subtract(this.target, this.eye()));
    const up = vec3.cross(right, fwd);
    vec3.addScaled(this.target, right, -dx * s, this.target);
    vec3.addScaled(this.target, up, dy * s, this.target);
    this.changed();
  }
}

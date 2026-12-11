// Draws every trail segment as a camera-facing quad of constant pixel width.

struct TrailParams {
  count: u32,
  trailLen: u32,
  head: u32,
  pad: u32,
  speedHi: f32,
  alpha: f32,
  pad2: vec2f,
};

@group(1) @binding(0) var<uniform> tp: TrailParams;
@group(1) @binding(1) var<storage, read> trails: array<vec4f>;

struct TrailOut {
  @builtin(position) pos: vec4f,
  @location(0) color: vec4f,
};

@vertex
fn trailsVs(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> TrailOut {
  let segs = tp.trailLen - 1u;
  let particle = inst / segs;
  let k = inst % segs;   // 0 = newest segment
  let base = particle * tp.trailLen;
  let ia = (tp.head + tp.trailLen - k) % tp.trailLen;
  let ib = (tp.head + tp.trailLen - k - 1u) % tp.trailLen;
  let a = trails[base + ia];
  let b = trails[base + ib];
  let ca = view.viewProj * vec4f(cellToWorld(a.xyz), 1.0);
  let cb = view.viewProj * vec4f(cellToWorld(b.xyz), 1.0);
  // Corner: x selects the end, y the side.
  let corners = array<vec2f, 6>(vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
                                vec2f(0.0, -1.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let c = corners[vi];
  let sa = ca.xy / ca.w;
  let sb = cb.xy / cb.w;
  var dir = (sb - sa) * view.viewport.xy;
  if (length(dir) < 1e-4) { dir = vec2f(1.0, 0.0); }
  let nrm = normalize(vec2f(-dir.y, dir.x)) * view.viewport.zw * view.options.w;
  let clip = select(ca, cb, c.x > 0.5);
  let fade = 1.0 - (f32(k) + c.x) / f32(segs);
  var out: TrailOut;
  out.pos = clip + vec4f(nrm * c.y * clip.w, 0.0, 0.0);
  let speed = select(a.w, b.w, c.x > 0.5);
  out.color = vec4f(colormap(speed / tp.speedHi) * 0.9 + 0.1, tp.alpha * fade);
  // Hide degenerate segments (both ends identical: freshly respawned).
  if (all(a.xyz == b.xyz)) { out.pos = vec4f(2.0, 2.0, 2.0, 1.0); }
  return out;
}

@fragment
fn trailsFs(in: TrailOut) -> @location(0) vec4f {
  return in.color;
}

// Obstacle surface: ray-march the trilinearly filtered obstacle indicator
// (scalarTex.w) to its 0.5 isosurface, shade it and write the depth.

@group(0) @binding(1) var scalarTex: texture_3d<f32>;
@group(0) @binding(2) var linearSampler: sampler;

fn solidAt(p: vec3f) -> f32 {
  return textureSampleLevel(scalarTex, linearSampler, worldToUvw(p), 0.0).w;
}

struct SurfaceOut {
  @location(0) color: vec4f,
  @builtin(frag_depth) depth: f32,
};

@fragment
fn surfaceFs(@builtin(position) fragCoord: vec4f) -> SurfaceOut {
  let ray = pixelRay(fragCoord.xy);
  let span = intersectBox(ray);
  if (span.x >= span.y || view.options.y < 0.5) { discard; }
  let voxel = 1.0 / view.boxHalf.w;
  let dt = voxel * 0.5;
  var t = span.x;
  var prev = t;
  var hit = false;
  let maxSteps = i32(ceil((span.y - span.x) / dt)) + 1;
  for (var k = 0; k < maxSteps; k++) {
    if (solidAt(ray.origin + ray.dir * t) > 0.5) { hit = true; break; }
    prev = t;
    t += dt;
  }
  if (!hit) { discard; }
  // Bisection refinement between prev (outside) and t (inside).
  var a = prev;
  var b = t;
  for (var k = 0; k < 6; k++) {
    let m = 0.5 * (a + b);
    if (solidAt(ray.origin + ray.dir * m) > 0.5) { b = m; } else { a = m; }
  }
  let p = ray.origin + ray.dir * b;
  let h = voxel;
  let g = vec3f(
    solidAt(p + vec3f(h, 0.0, 0.0)) - solidAt(p - vec3f(h, 0.0, 0.0)),
    solidAt(p + vec3f(0.0, h, 0.0)) - solidAt(p - vec3f(0.0, h, 0.0)),
    solidAt(p + vec3f(0.0, 0.0, h)) - solidAt(p - vec3f(0.0, 0.0, h)),
  );
  var nrm = -normalize(g + vec3f(1e-6));
  if (dot(nrm, ray.dir) > 0.0) { nrm = -nrm; }
  let l1 = normalize(vec3f(0.4, 0.8, 0.5));
  let l2 = normalize(vec3f(-0.6, -0.2, -0.4));
  let base = view.surfaceColor.rgb;
  let diff = max(dot(nrm, l1), 0.0) * 0.8 + max(dot(nrm, l2), 0.0) * 0.25 + 0.18;
  let hv = normalize(l1 - ray.dir);
  let spec = pow(max(dot(nrm, hv), 0.0), 40.0) * 0.35;
  let rim = pow(1.0 - max(dot(nrm, -ray.dir), 0.0), 3.0) * 0.25;
  return SurfaceOut(vec4f(base * diff + vec3f(spec + rim), 1.0), depthOf(p));
}

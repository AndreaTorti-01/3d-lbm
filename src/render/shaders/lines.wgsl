// Domain bounding box (line list) and the inlet / lid marker.

struct LineOut {
  @builtin(position) pos: vec4f,
  @location(0) color: vec4f,
};

@vertex
fn linesVs(@location(0) p: vec3f, @location(1) color: vec4f) -> LineOut {
  return LineOut(view.viewProj * vec4f(p * view.boxHalf.xyz, 1.0), color);
}

@fragment
fn linesFs(in: LineOut) -> @location(0) vec4f {
  return in.color;
}

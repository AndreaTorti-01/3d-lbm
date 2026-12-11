/** WebGPU adapter / device setup. */

export interface GpuContext {
  device: GPUDevice;
  adapter: GPUAdapter;
  /** Largest storage buffer binding the device accepts, in bytes. */
  maxStorageBinding: number;
}

export class WebGpuUnavailableError extends Error {}

export async function initGpu(): Promise<GpuContext> {
  if (!('gpu' in navigator) || !navigator.gpu) {
    throw new WebGpuUnavailableError(
      'This browser does not expose WebGPU. Use a recent Chrome or Edge, Safari 26+, or Firefox 141+ (Windows), served over https or localhost.',
    );
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new WebGpuUnavailableError('No suitable GPU adapter was found (WebGPU may be disabled or blocklisted).');
  const lim = adapter.limits;
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
      maxBufferSize: lim.maxBufferSize,
      maxComputeWorkgroupsPerDimension: lim.maxComputeWorkgroupsPerDimension,
    },
  });
  device.lost.then((info) => {
    if (info.reason !== 'destroyed') console.error('WebGPU device lost:', info.message);
  });
  return {
    device,
    adapter,
    maxStorageBinding: Math.min(lim.maxStorageBufferBindingSize, lim.maxBufferSize),
  };
}

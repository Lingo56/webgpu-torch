/**
 * fused_center_and_square kernel
 * Input:  x [batch_size, row_size]
 * Output0: centered [batch_size, row_size]  = x - mean(x, axis=-1, keepdim=True)
 * Output1: squared  [batch_size, row_size]  = (x - mean)^2
 *
 * One thread per row: each thread serially loops over row_size to compute the mean,
 * then writes centered and squared outputs. Workgroup count = ceil(batch_size / 256),
 * which stays well within the WebGPU 65535 dispatch limit even for large batch sizes.
 */

import type { KernelSpec } from '../kernel';

export const fusedCenterAndSquareKernel: KernelSpec = {
  name: 'fused_center_and_square',
  config: [],
  parameters: [
    { name: 'batch_size', shaderType: 'u32' },
    { name: 'row_size',   shaderType: 'u32' },
  ],
  inputs: [
    { name: 'input', shaderType: 'array<f32>' },
  ],
  outputs: [
    { name: 'centered', shaderType: 'array<f32>', size: 'batch_size * row_size' },
    { name: 'squared',  shaderType: 'array<f32>', size: 'batch_size * row_size' },
  ],
  workgroupSize: [256, 1, 1],
  workgroupCount: ['(batch_size + 255) / 256', 1, 1],
  workgroupVariables: [],
  shader: `
    let row = global_id.x;
    if (row >= parameters.batch_size) { return; }

    let base = row * parameters.row_size;

    // Compute mean for this row
    var sum = 0.0f;
    for (var col = 0u; col < parameters.row_size; col = col + 1u) {
      sum += input[base + col];
    }
    let mean = sum / f32(parameters.row_size);

    // Write centered and squared outputs
    for (var col = 0u; col < parameters.row_size; col = col + 1u) {
      let idx = base + col;
      let c = input[idx] - mean;
      centered[idx] = c;
      squared[idx]  = c * c;
    }
  `,
};

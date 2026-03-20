import type { KernelSpec } from '../kernel';

export const globalDistanceFusedKernel: KernelSpec = {
  name: 'global_distance_fused_D',
  config: [],
  parameters: [
    { name: 'num_rays', shaderType: 'u32' },
    { name: 'num_pts', shaderType: 'u32' },
    { name: 'eps', shaderType: 'f32' },
  ],
  inputs: [
    { name: 'rays_o', shaderType: 'array<f32>' },
    { name: 'rays_d', shaderType: 'array<f32>' },
    { name: 'points', shaderType: 'array<f32>' },
  ],
  outputs: [
    {
      name: 'D',
      shaderType: 'array<f32>',
      size: 'num_rays * num_pts * 3',
    },
  ],
  workgroupSize: [16, 16, 1],
  workgroupCount: ['(num_rays + 15) / 16', '(num_pts + 15) / 16', 1],
  workgroupVariables: [],

  shader: `
    let ray_idx = global_id.x;
    let pt_idx  = global_id.y;

    if (ray_idx >= parameters.num_rays || pt_idx >= parameters.num_pts) {
      return;
    }

    let ro_base = ray_idx * 3u;
    let ox = rays_o[ro_base + 0u];
    let oy = rays_o[ro_base + 1u];
    let oz = rays_o[ro_base + 2u];

    let rd_base = ray_idx * 3u;
    let dx = rays_d[rd_base + 0u];
    let dy = rays_d[rd_base + 1u];
    let dz = rays_d[rd_base + 2u];

    let p_base = pt_idx * 3u;
    let px = points[p_base + 0u];
    let py = points[p_base + 1u];
    let pz = points[p_base + 2u];

    // v = p - o
    let vx = px - ox;
    let vy = py - oy;
    let vz = pz - oz;

    let v_dot_d = vx * dx + vy * dy + vz * dz;
    let d_dot_d = dx * dx + dy * dy + dz * dz;
    let proj_s = v_dot_d / (d_dot_d + parameters.eps);

    // proj = proj_s * d
    let projx = proj_s * dx;
    let projy = proj_s * dy;
    let projz = proj_s * dz;

    // D = v - proj
    // TODO: THIS IS THE ONLY THING GOING WRONG!!!
    let D_x = vx - projx;
    let D_y = vy - projy;
    let D_z = vz - projz;

    // write out
    let flat_idx = ray_idx * parameters.num_pts + pt_idx;
    let base3 = flat_idx * 3u;
    D[base3] = D_x;
    D[base3 + 1u] = D_y;
    D[base3 + 2u] = D_z;
  `,
};
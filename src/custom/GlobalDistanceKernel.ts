/**
 * global_distance kernel: computes intermediate projection values
 * for every (ray, point) pair, used by the TS caller to finish
 * computing perpendicular distances.
 *
 * Inputs:
 *   rays_o  [num_rays, 3]
 *   rays_d  [num_rays, 3]
 *   points  [num_pts,  3]
 *
 * Outputs:
 *   proj [num_rays, num_pts, 3] — projection of v onto d, i.e. (v·d / (d·d+eps)) * d
 */

import type { KernelSpec } from '../kernel';

export const globalDistanceKernel: KernelSpec = {
  name: 'global_distance',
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
      name: 'proj',
      shaderType: 'array<f32>',
      size: 'num_rays * num_pts * 3',
    },
  ],
  workgroupSize: [16, 16, 1],
  workgroupCount: ['(num_rays + 15) / 16', '(num_pts + 15) / 16', 1],
  workgroupVariables: [],
  shader: `
    let ray_idx = global_id.x;
    let pt_idx = global_id.y;

    if (ray_idx >= parameters.num_rays || pt_idx >= parameters.num_pts) {
      return;
    }

    let ox = rays_o[ray_idx * 3u];
    let oy = rays_o[ray_idx * 3u + 1u];
    let oz = rays_o[ray_idx * 3u + 2u];

    let dx = rays_d[ray_idx * 3u];
    let dy = rays_d[ray_idx * 3u + 1u];
    let dz = rays_d[ray_idx * 3u + 2u];

    let px = points[pt_idx * 3u];
    let py = points[pt_idx * 3u + 1u];
    let pz = points[pt_idx * 3u + 2u];

    // v = p - o
    let vx = px - ox;
    let vy = py - oy;
    let vz = pz - oz;

    let d_dot_d = dx * dx + dy * dy + dz * dz;
    let v_dot_d = vx * dx + vy * dy + vz * dz;
    let proj_s  = v_dot_d / (d_dot_d + parameters.eps);

    // write out
    let flat_idx = ray_idx * parameters.num_pts + pt_idx;
    let base3 = flat_idx * 3u;
    proj[base3]      = proj_s * dx;
    proj[base3 + 1u] = proj_s * dy;
    proj[base3 + 2u] = proj_s * dz;
  `,
};

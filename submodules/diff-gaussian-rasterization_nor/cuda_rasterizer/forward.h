/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_FORWARD_H_INCLUDED
#define CUDA_RASTERIZER_FORWARD_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include <glm/gtx/pca.hpp>

namespace FORWARD
{
	// Perform initial steps for each Gaussian prior to rasterization.
	void preprocess(int P,int D, int M,
		const float* means3D,
		const glm::vec3* scales,
		const float scale_modifier,
		const glm::vec4* rotations,
		const float* opacities,
		const float* shs,
	    const float* sun_dir,
	    const int S_incident, 
	    const int S_direct,
	    const glm::vec3* incidents_shs,
	    const glm::vec3* direct_shs,
	    const float* visibility_shs,
	    float* global_incident_lights,
	    float* local_incident_lights,
		bool* clamped,
		const float* cov3D_precomp,
		const float* colors_precomp,
		const float* viewmatrix,
		const float* projmatrix,
		const glm::vec3* cam_pos,
		const int W, int H,
		const float focal_x, float focal_y,
		const float tan_fovx, float tan_fovy, float skew_ratio,
		const float kernel_size,
		int* radii,
		float2* means2D,
		float3* view_points,
		float* depths,
		float* camera_planes,
		float2* ray_planes,
		float* ts,
		float3* normals,
		float* cov3Ds,
		float* rgb,
		float4* conic_opacity,
		const dim3 grid,
		uint32_t* tiles_touched,
		bool prefiltered,
		bool visibility_only,
		bool integrate = false,
		float* invraycov3Ds = nullptr,
		bool* condition = nullptr);

	// Main rasterization method.
	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		const float* view_points,
		const float2* means2D,
		const float* global_incident_lights,
		const float* local_incident_lights,
        const float* visibility_shs,
		const float* colors,
		const float* ts,
		const float* camera_planes,
		const float2* ray_planes,
		const float3* normals,
		const float4* conic_opacity,
		const float focal_x, float focal_y,
		float* out_alpha,
		uint32_t* n_contrib,
		const float* bg_color,
		float* out_color,
		float* out_coord,
		float* out_mcoord,
		float* out_normal,
		float* out_depth,
		float* out_mdepth,
		float* out_distortion,
		float* out_brdf,
		float* accum_coord,
		float* accum_depth,
		float* normal_length,
		bool geo,
		bool depth, bool visibility_only);

	//follow code is adopted from GOF for marching tetrahedra https://github.com/autonomousvision/gaussian-opacity-fields
	// Perform initial steps for each Point prior to integration.
	void preprocess_points(int PN, int D, int M,
		const float* points3D,
		const float* viewmatrix,
		const float* projmatrix,
		const glm::vec3* cam_pos,
		const int W, int H,
		const float focal_x, float focal_y,
		const float tan_fovx, float tan_fovy,
		float2* points2D,
		float* depths,
		const dim3 grid,
		uint32_t* tiles_touched,
		bool prefiltered);

	

}

#endif

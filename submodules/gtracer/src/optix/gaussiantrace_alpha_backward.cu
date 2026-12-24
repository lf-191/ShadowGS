// Alpha-only specialization. Traversal, hit ordering, thresholds and geometry match the full path.
#include "gaussiantrace_alpha_backward.h"
#include <optix.h>

namespace gtracer {

extern "C" {
	__constant__ Gaussiantrace_alpha_backward::Params params;
}

extern "C" __global__ void __raygen__rg() {
	const uint3 idx = optixGetLaunchIndex();
	float O_final = params.alpha[idx.x];
	if (O_final==0.0f) return;

	glm::vec3 ray_o = params.ray_origins[idx.x];
	glm::vec3 ray_d = params.ray_directions[idx.x];
	glm::vec3 ray_origin;
	float grad_alpha = params.grad_alpha[idx.x];

	float T = 1.0f, t_start = 0.0f, t_curr = 0.0f;

	HitInfo hitArray[MAX_BUFFER_SIZE];
	unsigned int hitArrayPtr0 = (unsigned int)((uintptr_t)(&hitArray) & 0xFFFFFFFF);
    unsigned int hitArrayPtr1 = (unsigned int)(((uintptr_t)(&hitArray) >> 32) & 0xFFFFFFFF);

	int k=0;
	while ((t_start < T_SCENE_MAX) && (T > params.transmittance_min)){
		k++;
		ray_origin = ray_o + t_start * ray_d;
		
		for (int i = 0; i < MAX_BUFFER_SIZE; ++i) {
			hitArray[i].t = 1e16f;
			hitArray[i].primIdx = -1;
		}
		optixTrace(
			params.handle,
			make_float3(ray_origin.x, ray_origin.y, ray_origin.z),
			make_float3(ray_d.x, ray_d.y, ray_d.z),
			0.0f,                // Min intersection distance
			T_SCENE_MAX,               // Max intersection distance
			0.0f,
			OptixVisibilityMask(255), // Specify always visible
			OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES,
			0,                   // SBT offset
			1,                   // SBT stride
			0,                   // missSBTIndex
			hitArrayPtr0,
			hitArrayPtr1
		);

		for (int i = 0; i < MAX_BUFFER_SIZE; ++i) {
			int primIdx = hitArray[i].primIdx;

			if (primIdx == -1) {
				t_curr = T_SCENE_MAX;
				break;
			}
			else{
				t_curr = hitArray[i].t;
				int gs_idx = params.gs_idxs[primIdx];

				float o = params.opacity[gs_idx];
				glm::vec3 mean3D = params.means3D[gs_idx];
				glm::mat3x3 SinvR = params.SinvR[gs_idx];

				glm::vec3 ray_o_mean3D = ray_o - mean3D;
				glm::vec3 o_g = SinvR * ray_o_mean3D; 
				glm::vec3 d_g = SinvR * ray_d;
				float dot_dg_dg = max(1e-6f, glm::dot(d_g, d_g));
				float d = -glm::dot(o_g, d_g) / dot_dg_dg;

				glm::vec3 pos = ray_o + d * ray_d;
				glm::vec3 mean_pos = mean3D - pos;
				glm::vec3 p_g = SinvR * mean_pos; 

				float G = __expf(-0.5f * glm::dot(p_g, p_g));
				float alpha = min(0.99f, o * G);
				if (alpha<params.alpha_min) continue;

				T *= (1 - alpha);

				float dL_dd = 0.0f;

                // Same alpha term as the full backward with unused output gradients zero.
                float dL_dalpha = grad_alpha * (1.0f - O_final) / max(1e-6f, 1 - alpha);
				

					
				float dL_do = dL_dalpha * G;
				float dL_dG = dL_dalpha * o;
				glm::vec3 dL_dpg = -dL_dG * G * p_g;
				glm::mat3x3 dL_dSinvR = glm::outerProduct(dL_dpg, mean_pos);
				
				glm::vec3 dL_dmean_pos = glm::transpose(SinvR) * dL_dpg;
				glm::vec3 dL_dmean3D = dL_dmean_pos;

				dL_dd -= glm::dot(dL_dmean_pos, ray_d);

				glm::vec3 dL_dog = -dL_dd / dot_dg_dg * d_g;
				glm::vec3 dL_ddg = -dL_dd / dot_dg_dg * o_g + 2 * dL_dd * glm::dot(o_g, d_g) / max(1e-6f, dot_dg_dg * dot_dg_dg) * d_g;

				dL_dSinvR += glm::outerProduct(dL_dog, ray_o_mean3D);
				dL_dmean3D -= glm::transpose(SinvR) * dL_dog;
				dL_dSinvR += glm::outerProduct(dL_ddg, ray_d);

        		atomic_add((float*)(params.grad_means3D+gs_idx), dL_dmean3D);
				atomicAdd(params.grad_opacity+gs_idx, dL_do);

				float* grad_SinvR = (float*)(params.grad_SinvR + gs_idx);
				for (int j=0; j<9;++j){
					atomicAdd(grad_SinvR+j, dL_dSinvR[j/3][j%3]);
				}

				if (T < params.transmittance_min){
					break;
				}
			}
		}
		if (t_curr==0.0f) break;
		t_start += t_curr;
	}
}

extern "C" __global__ void __miss__ms() {
}

extern "C" __global__ void __closesthit__ch() {
}

extern "C" __global__ void __anyhit__ah() {
	unsigned int hitArrayPtr0 = optixGetPayload_0();
    unsigned int hitArrayPtr1 = optixGetPayload_1();

    HitInfo* hitArray = (HitInfo*)((uintptr_t)hitArrayPtr0 | ((uintptr_t)hitArrayPtr1 << 32));

	float THit = optixGetRayTmax();
    int i_prim = optixGetPrimitiveIndex();
	HitInfo newHit = {THit, i_prim};

	for (int i = 0; i < MAX_BUFFER_SIZE; ++i) {
        if (hitArray[i].t > newHit.t) {
			host_device_swap<HitInfo>(hitArray[i], newHit);
        }
    }
	if (THit < hitArray[MAX_BUFFER_SIZE - 1].t) {
        optixIgnoreIntersection(); 
    }

}

}

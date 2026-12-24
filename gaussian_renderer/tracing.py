import torch
from scene.gaussian_model import GaussianModel


def render_trace(
    rays_o, rays_d, pc: GaussianModel, pipe, bg_color: torch.Tensor, scaling_modifier=1.0, override_color=None
):
    outputs = pc.trace(rays_o, rays_d)
    alpha = outputs["alpha"][:, None]
    depth = outputs["depth"][:, None]
    vis = outputs["vis"][:, None]
    render = outputs["render"]
    render = render + bg_color * (1 - alpha)
    return {
        "render": render,
        "depth": depth,
        "alpha": alpha,
        "vis": vis,
    }


def render_trace_alpha(
    rays_o, rays_d, pc: GaussianModel, pipe, bg_color: torch.Tensor, scaling_modifier=1.0, override_color=None
):
    return {"alpha": pc.trace_alpha(rays_o, rays_d)[:, None]}

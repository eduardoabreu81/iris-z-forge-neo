# Iris-Z support for reForge (Panchovix)
# Iris-Z as a ComfyUI model, for reForge's own loader and sampler: the extension's DiT (native/transformer.py) on
# ComfyUI's layers, in the FLUX.2 [klein] family Iris-Z comes from (text encoder, VAE, latents, prediction, LoRA names).
# Imports ComfyUI: only reforge.py loads this module.

import comfy.conds
import comfy.model_base
import comfy.patcher_extension
import comfy.supported_models

from . import contracts
from .native.transformer import IrisZDiT, Layers

FAMILY = "IrisZ"  # reForge names a family after its ComfyUI class

# (noise of the rows about to be sampled) -> (what the generation runs, the other grid's latent); set by reforge.py
other_grid = None


class ComfyIrisZDiT(IrisZDiT):
    def __init__(self, image_model=None, out_channels=None, dtype=None, device=None, operations=None, **config):
        super().__init__(layers=Layers(operations, dtype, device), **config)
        self.dtype = dtype
        self.patch_size = 1

    def forward(self, x, timestep, context, control=None, transformer_options={}, **kwargs):  # noqa: B006
        wrappers = comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                                                            transformer_options)
        return comfy.patcher_extension.WrapperExecutor.new_class_executor(self._forward, self, wrappers).execute(
            x, timestep, context, control, transformer_options, **kwargs)

    def _forward(self, x, timestep, context, control=None, transformer_options={}, iris_z_grid=None,  # noqa: B006
                 iris_z_task=contracts.IMAGE, **kwargs):
        if iris_z_grid is None:
            iris_z_grid = contracts.companion_noise(None, x)
        return self.sampled_velocity(iris_z_task, x, iris_z_grid, timestep, context, transformer_options)


class IrisZModel(comfy.model_base.Flux2):
    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLUX, device=None):
        super().__init__(model_config, model_type, device=device, unet_model=ComfyIrisZDiT)
        self.memory_usage_factor_conds = ()

    def concat_cond(self, **kwargs):
        return None

    def extra_conds(self, **kwargs):
        # no reference pictures: the sequence's second grid is the depth, or the picture it is read from
        kwargs.pop("reference_latents", None)
        out = super().extra_conds(**kwargs)
        out.pop("guidance", None)
        task, grid = other_grid(kwargs["noise"])
        if task != contracts.IMAGE:
            grid = self.process_latent_in(grid)
        # a condition of the sampler's own, so every part of a batch, a region or a tile gets its part of it
        out["iris_z_grid"] = comfy.conds.CONDNoiseShape(grid.to(kwargs["device"]))
        out["iris_z_task"] = comfy.conds.CONDConstant(task)
        return out

    def extra_conds_shapes(self, **kwargs):
        return {}


class IrisZ(comfy.supported_models.Flux2):
    unet_config = {"image_model": "iris_z"}

    def __init__(self, unet_config):
        super().__init__(unet_config)
        # every sequence holds two grids, twice the image tokens of a Klein 9B picture of the same size
        self.memory_usage_factor *= 2

    def get_model(self, state_dict, prefix="", device=None):
        return IrisZModel(self, device=device)

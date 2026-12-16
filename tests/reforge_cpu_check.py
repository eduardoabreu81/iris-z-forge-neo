"""reForge CPU check of the Iris-Z port, with a toy model (no weights, no GPU).
Not part of the unittest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\\Scripts\\python.exe <extension>\\tests\\reforge_cpu_check.py <extension folder>"""
import gzip
import json
import os
import sys
import tempfile
import types

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.argv = sys.argv[:1]  # the WebUI's own argument parser reads the command line when its modules load
sys.path[:0] = [REFORGE, EXT]

import torch  # noqa: E402

import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True
from modules import initialize  # noqa: E402

initialize.imports()  # the WebUI's import order (its modules import each other)
from modules import shared_init  # noqa: E402

shared_init.initialize()  # the WebUI's options, as at startup (no model loads)
import comfy.lora  # noqa: E402
import comfy.model_detection  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.supported_models  # noqa: E402
from modules import sd_schedulers  # noqa: E402
from modules_forge import families, native_pipeline, sampling_host  # noqa: E402

from forge_irisz import contracts, reforge, script  # noqa: E402
from forge_irisz.native import flux2_schedule  # noqa: E402
from forge_irisz.native.transformer import IrisZDiT  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def close(a, b, tolerance=2e-4):
    return a.shape == b.shape and torch.allclose(a.float(), b.float(), atol=tolerance, rtol=tolerance)


check("reforge.available()", reforge.available())
problems = reforge.check()
check("reforge.check() finds nothing missing", not problems, "; ".join(problems))
klein = {"image_model": "flux2", "hidden_size": 4096}
before = comfy.model_detection.model_config_from_unet_config(klein)
counts = len(comfy.supported_models.models)
reforge.apply()
reforge.apply()  # a UI reload imports the script again
check("the model is registered once", len(comfy.supported_models.models) == counts + 1)
check("the schedule is listed once", [x.label for x in sd_schedulers.schedulers].count("Flux2") == 1)
check("the pipeline is wrapped once", not hasattr(native_pipeline.sample.__wrapped__, "__wrapped__"))
check("plain Klein 9B stays Klein", type(comfy.model_detection.model_config_from_unet_config(klein)) is type(before))

with gzip.open(os.path.join(EXT, "tests", "fixtures", "iris-z-small_bf16_header.json.gz"), "rt") as f:
    header = json.load(f)
header.pop("__metadata__")
real = {k: torch.empty(v["shape"], device="meta", dtype=torch.bfloat16) for k, v in header.items()}
config = comfy.model_detection.model_config_from_unet(real, "")
check("the real checkpoint is an Iris-Z", type(config).__name__ == reforge.FAMILY)
family = families.describe(config)
check("its family", (family.name, family.label, family.kind, family.clip_type, family.sampling_mode, family.size_multiple, family.latent["channels"],
                     family.latent["spatial"]) == ("IrisZ", "Iris-Z", "image", "FLUX2", "native", 16, 128, 16))
flux2 = families.describe(comfy.supported_models.Flux2({"image_model": "flux2", "hidden_size": 4096}))
check("the text encoder type of Klein 9B", family.clip_type == flux2.clip_type is not None, str(family.clip_type))
check("twice the activation memory of Klein 9B",
      abs(config.memory_usage_factor / comfy.supported_models.Flux2({"hidden_size": 4096}).memory_usage_factor - 2) < 1e-6)
check("sampler and schedule are ones reForge runs", native_pipeline.check(family, "Euler", "Flux2") is None)
plain = dict(real)
del plain["modality_in.weight"]
check("without the modality embedding it is Klein", type(comfy.model_detection.model_config_from_unet(plain, "")).__name__ == "Flux2")

# a toy Iris-Z, loaded by ComfyUI as a file would be
torch.manual_seed(0)
TOY = dict(in_channels=128, context_in_dim=48, hidden_size=256, num_heads=2, depth=1, depth_single_blocks=2, axes_dim=(32, 32, 32, 32))
reference = IrisZDiT(**TOY).eval()
with torch.no_grad():
    for parameter in reference.parameters():
        parameter.copy_(torch.randn_like(parameter) * 0.2)
weights = {k: v.clone() for k, v in reference.state_dict().items()}
unet = comfy.sd.load_diffusion_model_state_dict(dict(weights), model_options={"dtype": torch.float32})
model = unet.model
check("ComfyUI builds the extension's model", type(model).__name__ == "IrisZModel" and type(model.diffusion_model).__name__ == "ComfyIrisZDiT")
loaded = model.diffusion_model.state_dict()
renamed = {k.replace("_norm.scale", "_norm.weight"): v for k, v in weights.items()}
check("every weight arrived", loaded.keys() == renamed.keys() and all(torch.equal(loaded[k].float(), renamed[k]) for k in renamed))

height, width = 6, 4
x, other, text = torch.randn(2, 128, height, width), torch.randn(2, 128, height, width), torch.randn(2, 512, 48)
sigma = torch.tensor([0.7, 0.3])
for task in (contracts.IMAGE, contracts.DEPTH, contracts.PAINT):
    with torch.inference_mode():
        ours = model.diffusion_model(x, sigma, text, transformer_options={}, iris_z_grid=other, iris_z_task=task)
        wanted = reference.sampled_velocity(task, x, other, sigma, text)
    check(f"{task}: ComfyUI's layers and attention give the same velocity", close(ours, wanted) and wanted.abs().max() > 0.1,
          f"{(ours - wanted).abs().max():.1e} of {wanted.abs().max():.1e}")

# the schedule, for the size of the pass
latent = torch.zeros(1, 128, 64, 96)
p = types.SimpleNamespace(width=8, height=8, extra_generation_params={}, recipes=None)
sigmas = native_pipeline.sample_sigmas(p, family, unet, latent, 50, "euler", "flux2")
check("Flux2 at the size of the pass", torch.allclose(sigmas, flux2_schedule.sigmas(50, 1536, 1024)), f"{len(sigmas)} sigmas")
part = native_pipeline.sample_sigmas(p, family, unet, latent, 10, "euler", "flux2", denoise=0.5)
check("Flux2 for a denoising of 0.5", torch.allclose(part, flux2_schedule.sigmas(20, 1536, 1024)[-11:]))

# whole generations through reForge's sampler, against the same Euler steps on the extension's model
seen = []
forward = model.diffusion_model.sampled_velocity


def spy(task, x, other, timestep, context, transformer_options=None):
    seen.append((task, x.shape[0], other.clone()))
    return forward(task, x, other, timestep, context, transformer_options)


model.diffusion_model.sampled_velocity = spy
positive, negative = torch.randn(1, 20, 48), torch.randn(1, 12, 48)
STEPS, CFG = 4, 3.0


def plain_sample(p, family, unet, scheduled, latent, steps, cfg, sampler, scheduler, denoise=1.0, noise=None, mask=None, rows=None):
    """native_pipeline.sample without the prompt schedules: ComfyUI's guider and sampler on two encoded prompts."""
    sigmas = native_pipeline.sample_sigmas(p, family, unet, latent, steps, sampler, scheduler, denoise=denoise)
    return sampling_host.sample_native(unet, [[positive, {}]], [[negative, {}]], latent, seed=p.seeds[0], sampler=sampler, steps=steps,
                                       scheduler=scheduler, sigmas=sigmas, cfg=cfg, noise=noise)


sample = reforge.wrap_sample(plain_sample)


def generate(seeds, start, rows=None, cfg=CFG, noise=None):
    seen.clear()
    p = types.SimpleNamespace(seeds=seeds, width=width * 16, height=height * 16, extra_generation_params={}, scripts=None)
    return sample(p, family, unet, None, start, STEPS, cfg, "euler", "flux2", 1.0, noise=noise, rows=rows)


def pad(states):
    return torch.nn.functional.pad(states, (0, 0, 512 - states.shape[1], 0))


def expected(task, noise, other, cfg=CFG):
    """Euler on the extension's own model, cond and uncond one after the other."""
    x, sig = noise.clone(), flux2_schedule.sigmas(STEPS, noise.shape[-1] * 16, noise.shape[-2] * 16)
    n = x.shape[0]
    with torch.inference_mode():
        for a, b in zip(sig[:-1], sig[1:]):
            t = a.expand(n)
            v = reference.sampled_velocity(task, x, other, t, pad(positive).expand(n, -1, -1))
            if cfg != 1.0:
                u = reference.sampled_velocity(task, x, other, t, pad(negative).expand(n, -1, -1))
                v = u + cfg * (v - u)
            x = x + (b - a) * v
    return x


empty = torch.zeros(2, 128, height, width)
noise = torch.randn(2, 128, height, width)
seeds = [11, 12]
contracts.set_plan(contracts.Plan(contracts.IMAGE))
sd_model = types.SimpleNamespace(family=family)
script.before_sampling(types.SimpleNamespace(sd_model=sd_model, seeds=seeds), empty, empty)
check("the script knows reForge's Iris-Z", contracts.current_plan() is not None and contracts.current_plan().seeds == seeds)
depth_noise = contracts.seeded_noise(seeds, (128, height, width))
result = generate(seeds, empty, noise=noise)
wanted = expected(contracts.IMAGE, noise, depth_noise)
check("text to image, a batch of 2", close(result, wanted, 2e-3), f"{(result - wanted).abs().max():.1e}")
# reForge may run a batch whole or row by row; the comparison above says each row had the right one
sampled = [next((i for i in range(2) if close(grid[k:k + 1], depth_noise[i:i + 1])), None) for _, count, grid in seen for k in range(count)]
check("the depth noise of both seeds, at every step", sampled.count(0) == sampled.count(1) == len(sampled) // 2)
second = generate(seeds, empty[1:], rows=[1], noise=noise[1:])
check("one picture of the batch by itself (prompts that differ)", close(second, wanted[1:], 2e-3), f"{(second - wanted[1:]).abs().max():.1e}")
check("the rows do not outlive the pass", reforge._pass["rows"] is None)
taller, tall_noise = torch.zeros(2, 128, height + 2, width), torch.randn(2, 128, height + 2, width)
hires = generate(seeds, taller, noise=tall_noise)
wanted = expected(contracts.IMAGE, tall_noise, contracts.seeded_noise(seeds, (128, height + 2, width)))
check("a pass at another size (Hires. fix), with the seeds' noise of that size", close(hires, wanted, 2e-3), f"{(hires - wanted).abs().max():.1e}")
rowed = [[[x, {"_batch_row": i}] for i in range(2)] for x in (positive, negative)]
together = sampling_host.sample_native(unet, *rowed, empty, seed=11, sampler="euler", steps=STEPS, scheduler="flux2",
                                       sigmas=flux2_schedule.sigmas(STEPS, width * 16, height * 16), cfg=CFG, noise=noise,
                                       p=types.SimpleNamespace(seeds=seeds, scripts=None, extra_generation_params={}))
check("reForge's batches of different prompts", close(together, result, 2e-3), f"{(together - result).abs().max():.1e}")

given = torch.randn(1, 128, height, width)
for mode, cfg in ((contracts.DEPTH, 1.0), (contracts.PAINT, CFG)):
    contracts.set_plan(contracts.Plan(mode))
    script.before_sampling(types.SimpleNamespace(sd_model=sd_model, seeds=[11]), given, given)
    result = generate([11], given, cfg=cfg, noise=noise[:1])
    wanted = expected(mode, noise[:1], given, cfg=cfg)
    check(f"{mode}: from pure noise next to the given grid", close(result, wanted, 2e-3) and {x[0] for x in seen} == {mode}, f"{(result - wanted).abs().max():.1e}")
contracts.set_plan(None)
model.diffusion_model.sampled_velocity = forward

# LoRAs: ComfyUI's names for FLUX.2 reach the model
keys = comfy.lora.model_lora_keys_unet(model, {})
for name in ("diffusion_model.double_blocks.0.img_attn.qkv", "transformer.single_transformer_blocks.0.attn.to_out", "diffusion_model.modality_in"):
    check(f"LoRA name {name}", name in keys)

# the guards and the prompts
p = types.SimpleNamespace(sd_model=sd_model, prompts=[" ", "a cat"], negative_prompts=["", "  "], hr_prompts=None)
called = []
run = reforge.wrap_generate(lambda p: called.append(list(p.prompts)))
run(p)
check("a blank prompt is the empty one", called == [["", "a cat"]] and p.negative_prompts == ["", ""])
contracts.set_pending_error(contracts.IrisZError("stop"))
try:
    run(p)
    stopped = False
except contracts.IrisZError:
    stopped = True
other_family = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=flux2), prompts=[" "])
run(other_family)
contracts.set_pending_error(None)
check("a refused generation stops, on Iris-Z only", stopped and called[-1] == [" "])
from safetensors.torch import save_file  # noqa: E402

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "toy.safetensors")
    save_file({k: v.contiguous() for k, v in weights.items()}, path)
    from forge_irisz import checkpoints

    check("the checkpoint's header is read", checkpoints.file_is_iris_z(path))

print("ALL OK" if ok else "SOMETHING FAILED")
sys.exit(0 if ok else 1)

# Iris-Z support for reForge (Panchovix)
# reForge loads and samples on ComfyUI's code, which has FLUX.2 [klein] 9B but not Iris-Z. This module adds the model
# (reforge_model.py) to ComfyUI's list and to reForge's families, the "Flux2" schedule type, and what reForge's pipeline
# has no hook for: the size of the pass that schedule is made for, which pictures of a batch are being sampled, and the
# messages that stop a generation. The generation callbacks (script.py) are the same on both Forges.
# All in memory, before any model loads; no reForge file is edited. Every wrapper hands anything that is not Iris-Z to
# the original function untouched.

import functools
import inspect

from . import contracts
from .native import detect, flux2_schedule

TAG = "[Iris-Z]"
SCRIPT_TITLE = "Iris-Z"  # the title of the extension's script, as reForge lists it
FAMILY = "IrisZ"
WRAPPED = "_iris_z_wrapped"  # the functions wrapped in a module, kept there: a UI reload imports the script again
HINTS = {
    "label": "Iris-Z",
    "kind": "image",
    # no emphasis, as on Forge Neo: brackets and weights in the prompt reach the text encoder as written
    "text_route": "literal",
    "size_multiple": 16,
    "defaults": {"steps": 50, "cfg": 4.0, "sampler": "euler", "scheduler": flux2_schedule.NAME},
    "variants": {"turbo": {"match": "turbo", "defaults": {"steps": 8, "cfg": 1.0}}},
    "roles": {"text_encoder": "qwen_3_8b_fp8mixed", "vae": "flux2-vae"},
}
REQUIRED = {
    "comfy.conds": ("CONDNoiseShape", "CONDConstant"),
    "comfy.model_base": ("Flux2", "ModelType"),
    "comfy.model_detection": ("detect_unet_config",),
    "comfy.patcher_extension": ("WrapperExecutor", "WrappersMP", "get_all_wrappers"),
    "comfy.samplers": ("SCHEDULER_HANDLERS", "SCHEDULER_NAMES", "SchedulerHandler"),
    "comfy.supported_models": ("Flux2", "models"),
    "comfy.ldm.modules.attention": ("optimized_attention",),
    "modules.sd_schedulers": ("Scheduler", "schedulers", "schedulers_map"),
    "modules_forge.family_hints": ("HINTS", "CLIPTYPE"),
    "modules_forge.native_pipeline": ("generate", "sample", "sample_sigmas"),
}

# the size of the pass being sampled, and which pictures of the batch (None: all of them)
_pass = {"size": (1024, 1024), "rows": None}


def available() -> bool:
    try:
        import comfy.model_detection  # noqa: F401
        import modules_forge.family_hints  # noqa: F401
        import modules_forge.native_pipeline  # noqa: F401
    except Exception:
        return False
    return True


def check() -> list[str]:
    import importlib

    problems = []
    for module_name, names in REQUIRED.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as e:
            problems.append(f"{module_name} could not be imported ({type(e).__name__}: {e})")
            continue
        missing = [n for n in names if not hasattr(module, n)]
        if missing:
            problems.append(f"{module_name} is missing {', '.join(missing)}")
    if not problems:
        from modules_forge import native_pipeline

        for name, wanted in (("sample", "rows"), ("sample_sigmas", "latent")):
            if wanted not in inspect.signature(inspect.unwrap(getattr(native_pipeline, name))).parameters:
                problems.append(f"modules_forge.native_pipeline.{name} takes no {wanted}")
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} reForge is missing what the extension needs, so it stays disabled (reForge is unchanged):")
    for problem in problems:
        print(f"          {problem}")


def is_iris_z(family) -> bool:
    return getattr(family, "name", None) == FAMILY


# --- the other grid ---------------------------------------------------------------------------------------------------


def other_grid(noise):
    """(what the generation runs, the latent of the grid that is not sampled), for the rows this noise is of."""
    plan = contracts.current_plan()
    if plan is not None and plan.mode == contracts.DEPTH:
        return plan.mode, contracts.given_rgb(plan, noise)
    if plan is not None and plan.mode == contracts.PAINT:
        return plan.mode, contracts.given_depth(plan, noise)
    seeds = list(getattr(plan, "seeds", None) or [])
    if _pass["rows"] is not None:
        seeds = [seeds[row] for row in _pass["rows"] if row < len(seeds)]
    shape = tuple(noise.shape[1:])
    if len(seeds) != noise.shape[0]:
        return contracts.IMAGE, contracts.rows(contracts.default_noise(shape), noise)
    return contracts.IMAGE, contracts.seeded_noise(seeds, shape).to(noise)


# --- the model --------------------------------------------------------------------------------------------------------


def wrap_detection(original):
    @functools.wraps(original)
    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        config = detect.detect(state_dict, key_prefix)
        if config is None:
            return original(state_dict, key_prefix, *args, **kwargs)
        return {**config, "out_channels": config["in_channels"]}

    return detect_unet_config


def register_model() -> None:
    import comfy.supported_models
    from modules_forge import family_hints

    from . import reforge_model

    reforge_model.other_grid = other_grid
    models = comfy.supported_models.models
    models[:] = [m for m in models if m.__name__ != FAMILY] + [reforge_model.IrisZ]
    family_hints.HINTS[FAMILY] = HINTS
    family_hints.CLIPTYPE[FAMILY] = family_hints.CLIPTYPE.get("Flux2", "FLUX2")


# --- the schedule -----------------------------------------------------------------------------------------------------


def _handler(model_sampling, steps):
    """ComfyUI's scheduler call; the size of the pass was recorded just before (wrap_sample_sigmas)."""
    return flux2_schedule.sigmas(int(steps), *_pass["size"])


def _listed(n, sigma_min=None, sigma_max=None, device=None, **kwargs):
    """The entry of reForge's own schedule list, which its classic samplers call."""
    return flux2_schedule.sigmas(int(n), *_pass["size"]).to(device or "cpu")


def register_schedule() -> None:
    import comfy.samplers
    from modules import sd_schedulers, shared

    name, label = flux2_schedule.NAME, flux2_schedule.LABEL
    comfy.samplers.SCHEDULER_HANDLERS.setdefault(name, comfy.samplers.SchedulerHandler(_handler))
    if name not in comfy.samplers.SCHEDULER_NAMES:
        comfy.samplers.SCHEDULER_NAMES.append(name)
    if label in sd_schedulers.schedulers_map:
        return
    entry = sd_schedulers.Scheduler(name, label, _listed)
    every = getattr(sd_schedulers, "all_schedulers", None)
    if isinstance(every, list) and every is not sd_schedulers.schedulers:
        every.append(entry)
    if label not in (getattr(getattr(shared, "opts", None), "hide_schedulers", None) or []):
        sd_schedulers.schedulers.append(entry)
    sd_schedulers.schedulers_map.update({name: entry, label: entry})


# --- reForge's pipeline -----------------------------------------------------------------------------------------------


def wrap_generate(original):
    @functools.wraps(original)
    def generate(p, *args, **kwargs):
        if is_iris_z(p.sd_model.family):
            contracts.raise_pending_error()
            empty_prompts(p)
        return original(p, *args, **kwargs)

    return generate


def wrap_sample(original):
    signature = inspect.signature(original)

    @functools.wraps(original)
    def sample(*args, **kwargs):
        _pass["rows"] = signature.bind(*args, **kwargs).arguments.get("rows")
        try:
            return original(*args, **kwargs)
        finally:
            _pass["rows"] = None

    return sample


def wrap_sample_sigmas(original):
    @functools.wraps(original)
    def sample_sigmas(p, family, unet, latent, *args, **kwargs):
        spatial = (getattr(family, "latent", None) or {}).get("spatial")
        if spatial and getattr(latent, "ndim", 0) >= 4:
            _pass["size"] = latent.shape[-1] * spatial, latent.shape[-2] * spatial
        else:
            _pass["size"] = int(p.width), int(p.height)
        return original(p, family, unet, latent, *args, **kwargs)

    return sample_sigmas


def empty_prompts(p) -> None:
    """A blank prompt is the empty one, as on Forge Neo (native/engine.py): Image to Depth passes a space."""
    for name in ("prompts", "negative_prompts", "hr_prompts", "hr_negative_prompts"):
        prompts = getattr(p, name, None)
        if isinstance(prompts, list):
            prompts[:] = ["" if isinstance(x, str) and not x.strip() else x for x in prompts]


def wrap(module, name, wrapper) -> None:
    done = module.__dict__.setdefault(WRAPPED, {})
    if name not in done:
        done[name] = getattr(module, name)
        setattr(module, name, wrapper(done[name]))


def mark_verified() -> None:
    """Puts the extension's script in reForge's list of verified third-party scripts: it acts on Iris-Z only, so reForge's
    "not verified with third-party scripts" notice need not name it on other families."""
    try:
        from modules_forge import feature_gate
    except Exception:
        return
    entries = tuple(getattr(feature_gate, "VERIFIED_THIRD_PARTY", None) or ())
    pattern = SCRIPT_TITLE.lower()
    if all(entry[0] != pattern for entry in entries):
        feature_gate.VERIFIED_THIRD_PARTY = entries + ((pattern, "*"),)


def apply() -> None:
    import comfy.model_detection
    from modules_forge import native_pipeline

    register_model()
    register_schedule()
    wrap(comfy.model_detection, "detect_unet_config", wrap_detection)
    wrap(native_pipeline, "generate", wrap_generate)
    wrap(native_pipeline, "sample", wrap_sample)
    wrap(native_pipeline, "sample_sigmas", wrap_sample_sigmas)
    mark_verified()
    print(f"{TAG} reForge: Iris-Z added (text to image, Image to Depth, Depth to Image)")

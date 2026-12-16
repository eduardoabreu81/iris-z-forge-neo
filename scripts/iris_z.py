# Iris-Z support for Forge Neo
# Entry point: Forge Neo imports every scripts/*.py at startup, before the UI and before any model loads, which is
# when the model gets registered. Everything runs in the module scope; any failure leaves Forge Neo unchanged and
# says so in the console. On reForge (Panchovix) the model is registered in ComfyUI's code (forge_irisz/reforge.py).

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENABLED = False
REFORGE = False
HOST = "Forge Neo"

try:
    from forge_irisz import reforge

    if reforge.available():
        HOST = "reForge"
        _problems = reforge.check()
        if _problems:
            reforge.report(_problems)
        else:
            reforge.apply()
            ENABLED = REFORGE = True
    else:
        from forge_irisz.native import compat

        _problems = compat.check()
        if _problems:
            compat.report(_problems)
        else:
            from forge_irisz.native import patches

            patches.apply()
            ENABLED = True
except Exception:
    print(f"[Iris-Z] failed to enable, {HOST} is unchanged:")
    traceback.print_exc()

if ENABLED and not REFORGE:
    try:
        from forge_irisz.native import presets

        presets.hook()  # Forge Neo's preset registry: on every load, since a UI reload clears the callbacks
    except Exception as e:
        print(f"[Iris-Z] could not add its UI preset: {e}")


if ENABLED:
    from modules import scripts

    from forge_irisz import script as irisz_script

    class IrisZScript(scripts.Script):
        sorting_priority = 10
        create_group = False

        def title(self):
            return "Iris-Z"

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def ui(self, is_img2img):
            if not is_img2img:
                return []
            import gradio as gr

            with gr.Accordion("Iris-Z", open=False):
                mode = gr.Radio(list(irisz_script.MODES), value=irisz_script.MODE_IMAGE, label="Task",
                                elem_id="iris_z_task_mode")
                gr.Markdown("**Image to Depth**: the depth map of the input image, near = bright, at the input's "
                            "size. It ignores the prompt text, steps, CFG and denoising.\n\n"
                            "**Depth to Image**: put a depth map (near = bright) as the input image and describe the "
                            "new look in the prompt: the picture keeps the map's shapes and layout. It ignores "
                            "denoising.")
            return [mode]

        def before_process(self, p, *args):
            irisz_script.before_process(p, *args[:1])

        def process_before_every_sampling(self, p, *args, **kwargs):
            irisz_script.before_sampling(p, kwargs.get("noise"), kwargs.get("x"))

        def postprocess_image(self, p, pp, *args):
            irisz_script.postprocess_image(p, pp)

        def postprocess(self, p, processed, *args):
            irisz_script.postprocess(p)

"""Application Gradio — génération d'art africain stylisé via Stable Diffusion + LoRA.

Charge le pipeline de base une seule fois au démarrage, puis charge chaque adaptateur
LoRA de style comme adaptateur nommé (permet de changer de style sans recharger le
modèle complet à chaque appel). Déployée sur HuggingFace Spaces.
"""
import random

import gradio as gr
import torch
from diffusers import StableDiffusionPipeline

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"

# Un style = un adaptateur LoRA + son token déclencheur.
# Remplacer les chemins par vos poids entraînés (dossier local ou repo HF "user/nom-du-lora").
STYLES = {
    "Kente": {"lora": "outputs/lora-kente", "trigger": "sks kente art"},
    "Bogolan": {"lora": "outputs/lora-bogolan", "trigger": "sks bogolan art"},
    "Batik": {"lora": "outputs/lora-batik", "trigger": "sks batik art"},
    "Ndebele": {"lora": "outputs/lora-ndebele", "trigger": "sks ndebele art"},
}

EXAMPLES = [
    ["a village landscape, {trigger}", "blurry, low quality, watermark", 30, 7.5, 42],
    ["a portrait of a woman in traditional clothing, {trigger}", "blurry, low quality, watermark", 30, 7.5, 0],
    ["an abstract geometric pattern, {trigger}", "blurry, low quality, watermark", 25, 8.0, 7],
]

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print(f"Chargement du modèle de base sur {device}...")
pipe = StableDiffusionPipeline.from_pretrained(BASE_MODEL, torch_dtype=dtype).to(device)

loaded_styles = []
for name, cfg in STYLES.items():
    try:
        pipe.load_lora_weights(cfg["lora"], adapter_name=name)
        loaded_styles.append(name)
        print(f"  adaptateur '{name}' chargé depuis {cfg['lora']}")
    except Exception as e:
        print(f"  adaptateur '{name}' non chargé ({cfg['lora']} introuvable): {e}")

if not loaded_styles:
    loaded_styles = ["(aucun LoRA entraîné trouvé — mode base SD uniquement)"]


def generate(style: str, prompt: str, negative_prompt: str, steps: int, guidance_scale: float, seed: int):
    if style in STYLES and style in loaded_styles:
        pipe.set_adapters([style])
        trigger = STYLES[style]["trigger"]
        full_prompt = prompt.format(trigger=trigger) if "{trigger}" in prompt else f"{prompt}, {trigger}"
    else:
        full_prompt = prompt

    if seed is None or seed < 0:
        seed = random.randint(0, 2**32 - 1)
    generator = torch.Generator(device=device).manual_seed(int(seed))

    image = pipe(
        full_prompt,
        negative_prompt=negative_prompt or None,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance_scale),
        generator=generator,
    ).images[0]
    return image, int(seed)


with gr.Blocks(title="Art Africain — Stable Diffusion fine-tuné") as demo:
    gr.Markdown(
        "# Génération d'Art Africain Traditionnel\n"
        "Stable Diffusion fine-tuné par LoRA sur des styles d'art traditionnel africain "
        "(kente, bogolan, batik, Ndebele). Projet final — Modèles Génératifs, Master IA."
    )
    with gr.Row():
        with gr.Column():
            style = gr.Dropdown(choices=list(STYLES.keys()), value=list(STYLES.keys())[0], label="Style")
            prompt = gr.Textbox(
                label="Prompt",
                placeholder="a village landscape, {trigger}",
                value="a village landscape, {trigger}",
            )
            negative_prompt = gr.Textbox(
                label="Negative prompt",
                value="blurry, low quality, watermark, text, deformed",
            )
            steps = gr.Slider(10, 50, value=30, step=1, label="Étapes de débruitage")
            guidance_scale = gr.Slider(1.0, 15.0, value=7.5, step=0.5, label="Guidance scale (CFG)")
            seed = gr.Number(value=42, label="Graine (seed, -1 = aléatoire)", precision=0)
            btn = gr.Button("Générer", variant="primary")
        with gr.Column():
            output = gr.Image(label="Résultat")
            used_seed = gr.Number(label="Graine utilisée", interactive=False)

    gr.Examples(
        examples=EXAMPLES,
        inputs=[prompt, negative_prompt, steps, guidance_scale, seed],
    )

    btn.click(
        generate,
        inputs=[style, prompt, negative_prompt, steps, guidance_scale, seed],
        outputs=[output, used_seed],
    )

if __name__ == "__main__":
    demo.launch()

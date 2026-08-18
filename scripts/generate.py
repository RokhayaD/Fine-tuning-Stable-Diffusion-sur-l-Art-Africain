"""Génère des images à partir du modèle de base + un adaptateur LoRA entraîné.

Sert à la fois pour les figures qualitatives du rapport et pour produire l'ensemble
d'images "fake" utilisé par evaluate_fid.py.

Exemple :
    python scripts/generate.py --lora outputs/lora-kente --trigger "sks kente art" \
        --prompts prompts_eval.txt --out samples/kente --num-per-prompt 5
"""
import argparse
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline


def load_prompts(path: str | None, trigger: str) -> list[str]:
    if path and Path(path).exists():
        lines = [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        return [l.format(trigger=trigger) if "{trigger}" in l else l for l in lines]
    return [
        f"a village landscape in {trigger} style",
        f"a portrait of a woman wearing traditional clothing, {trigger} style",
        f"an abstract geometric pattern, {trigger} style",
        f"a market scene, {trigger} style",
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    ap.add_argument("--lora", required=True, help="Dossier des poids LoRA entraînés")
    ap.add_argument("--trigger", required=True, help='Token déclencheur, ex: "sks kente art"')
    ap.add_argument("--prompts", default=None, help="Fichier texte, une ligne par prompt")
    ap.add_argument("--negative-prompt", default="blurry, low quality, watermark, text, deformed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-per-prompt", type=int, default=5)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance-scale", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype)
    pipe.load_lora_weights(args.lora)
    pipe = pipe.to(device)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = load_prompts(args.prompts, args.trigger)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    n = 0
    for prompt in prompts:
        images = pipe(
            prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            num_images_per_prompt=args.num_per_prompt,
            generator=generator,
        ).images
        for img in images:
            img.save(out_dir / f"{n:04d}.png")
            n += 1
        print(f"  {n} images générées (dernier prompt: '{prompt}')")

    print(f"\n{n} images sauvegardées dans {out_dir}/")


if __name__ == "__main__":
    main()

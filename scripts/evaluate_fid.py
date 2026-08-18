"""Évalue les images générées : FID (fidélité/diversité) + CLIP score (adéquation au prompt).

Exemple :
    python scripts/evaluate_fid.py --real data/raw/kente/processed --fake samples/kente
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def compute_fid(real_dir: str, fake_dir: str, device: str) -> float:
    # pytorch-fid expose une CLI; on la réutilise pour éviter de redupliquer le calcul
    # de l'Inception network (plus fiable que de le réimplémenter à la main).
    cmd = [sys.executable, "-m", "pytorch_fid", real_dir, fake_dir, "--device", device]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    line = result.stdout.strip().splitlines()[-1]
    return float(line.split()[-1])


def compute_clip_score(fake_dir: str, prompts: list[str], device: str) -> float:
    import open_clip
    import torch
    from PIL import Image

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device=device
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    images = sorted(Path(fake_dir).glob("*.png")) + sorted(Path(fake_dir).glob("*.jpg"))
    if not images:
        return float("nan")

    scores = []
    with torch.no_grad():
        text_tokens = tokenizer(prompts).to(device)
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        for i, img_path in enumerate(images):
            img = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
            img_features = model.encode_image(img)
            img_features /= img_features.norm(dim=-1, keepdim=True)
            prompt_idx = min(i * len(prompts) // len(images), len(prompts) - 1)
            score = (img_features @ text_features[prompt_idx].T).item()
            scores.append(score)

    return sum(scores) / len(scores)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True, help="Dossier images réelles du style")
    ap.add_argument("--fake", required=True, help="Dossier images générées")
    ap.add_argument("--prompts", default=None, help="Fichier de prompts utilisés pour la génération (CLIP score)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="Chemin JSON pour sauvegarder les résultats")
    args = ap.parse_args()

    results = {"real_dir": args.real, "fake_dir": args.fake}

    print("Calcul du FID...")
    results["fid"] = compute_fid(args.real, args.fake, args.device)
    print(f"  FID = {results['fid']:.2f}  (plus bas = mieux)")

    if args.prompts and Path(args.prompts).exists():
        prompts = [l.strip() for l in Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
        print("Calcul du CLIP score...")
        results["clip_score"] = compute_clip_score(args.fake, prompts, args.device)
        print(f"  CLIP score = {results['clip_score']:.3f}  (plus haut = mieux, cosine similarity [-1,1])")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nRésultats sauvegardés dans {args.out}")


if __name__ == "__main__":
    main()

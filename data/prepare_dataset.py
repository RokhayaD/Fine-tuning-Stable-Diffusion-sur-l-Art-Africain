"""Nettoie et normalise les images brutes d'un style pour l'entraînement LoRA/DreamBooth.

Recadre en carré (center-crop), redimensionne à la résolution cible, convertit en JPEG
RGB, et écarte les images trop petites ou corrompues.

Exemple :
    python prepare_dataset.py --style kente --resolution 512
"""
import argparse
from pathlib import Path

from PIL import Image, ImageOps


def center_crop_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", required=True)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--src-dir", default=None)
    ap.add_argument("--min-resolution", type=int, default=384)
    args = ap.parse_args()

    src = Path(args.src_dir or f"data/raw/{args.style}")
    dst = src / "processed"
    dst.mkdir(parents=True, exist_ok=True)

    kept, skipped = 0, 0
    for path in sorted(src.glob("*.*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        try:
            img = Image.open(path)
            img = ImageOps.exif_transpose(img).convert("RGB")
        except Exception as e:
            print(f"  ignoré (corrompu) {path.name}: {e}")
            skipped += 1
            continue

        if min(img.size) < args.min_resolution:
            print(f"  ignoré (trop petit, {img.size}) {path.name}")
            skipped += 1
            continue

        img = center_crop_square(img)
        img = img.resize((args.resolution, args.resolution), Image.LANCZOS)
        out_path = dst / f"{kept:04d}.jpg"
        img.save(out_path, "JPEG", quality=95)
        kept += 1

    # metadata.json reste dans src/ (traçabilité pour le rapport) : il n'est PAS
    # copié dans dst/processed/, ce dossier servant de instance_data_dir à
    # l'entraînement, qui traite tout fichier présent comme une image.
    print(f"\n{kept} images prêtes dans {dst}/ ({skipped} écartées)")
    if kept < 10:
        print("Attention: moins de 10 images — DreamBooth/LoRA recommande 10-20 minimum.")


if __name__ == "__main__":
    main()

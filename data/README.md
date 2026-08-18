# Collecte des données — Art Traditionnel Africain

## Objectif

10 à 20 images par style minimum (le principe DreamBooth/LoRA n'a besoin que de peu
d'exemples). Viser plutôt 20-30/style si le temps le permet : plus de diversité aide
la généralisation et améliore le FID.

## Styles suggérés (choisir 2 à 4 selon le temps disponible)

| Style | Description | Catégories Wikimedia Commons à chercher |
|---|---|---|
| Kente | Tissage ghanéen, bandes colorées géométriques | `Kente cloth`, `Kente weaving` |
| Bogolan | Tissu malien teint à la boue fermentée, motifs symboliques | `Bogolan`, `Mud cloth` |
| Batik | Teinture à la cire, motifs africains (Afrique de l'Ouest/Est) | `African batik`, `Batik` |
| Art Ndebele | Peintures murales géométriques colorées (Afrique du Sud) | `Ndebele art`, `Ndebele house painting` |

## Sources recommandées (licences libres)

1. **Wikimedia Commons** (CC0 / CC-BY / CC-BY-SA) — utiliser
   `wikimedia_commons_downloader.py`, qui interroge l'API officielle et enregistre
   auteur + licence + URL source pour chaque image (obligatoire pour le rapport et pour
   le bonus "dataset original collecté").
2. **Smithsonian Open Access** (CC0) — collections d'art africain.
3. **The Metropolitan Museum of Art, Open Access** (CC0) — département "Arts of Africa,
   Oceania, and the Americas".
4. **HuggingFace Datasets Hub** — chercher `african art`, `kente`, `adire`, `bogolan`.

Éviter les images sous copyright non clarifié (recherche Google Images générique,
Pinterest, Instagram) : elles posent un problème légal et éthique pour un rapport
académique, et ne pourront pas justifier le bonus dataset.

## Critères de qualité

- Résolution native ≥ 512×512 (idéalement ≥ 768×768) pour éviter l'upscaling.
- Image représentative du style (motif visible, pas de texte/watermark envahissant).
- Diversité : couleurs, échelle du motif, support (tissu/mur/objet) si possible.
- Format final après `prepare_dataset.py` : JPEG RGB, recadré/centré en carré,
  résolution cible (512 ou 768) cohérente pour tout le batch d'entraînement.

## Métadonnées à conserver

`wikimedia_commons_downloader.py` écrit un `metadata.json` par style avec, pour chaque
image : `filename`, `source_url`, `author`, `license`. Ne pas supprimer ce fichier —
il sert de preuve de traçabilité pour le rapport (section Expériences / Dataset) et
pour le bonus "dataset original collecté par l'équipe".

## Pipeline

```bash
python data/wikimedia_commons_downloader.py --category "Kente cloth" --style kente --limit 25
python data/prepare_dataset.py --style kente --resolution 512
```

Le résultat final attendu par le script d'entraînement :

```
data/raw/<style>/processed/
├── 0001.jpg
├── 0002.jpg
├── ...
└── metadata.json
```

# Sujet B — Fine-tuning Stable Diffusion sur l'Art Africain

Projet final — Modèles Génératifs, Master IA (Chapitre 7, sujet 7.2.2).

## Objectif

Adapter Stable Diffusion pour générer des œuvres dans le style de l'art traditionnel
africain (**batik**, **kente**, **bogolan**, **art Ndebele**) via **LoRA** (recommandé) ou
**DreamBooth** complet, avec évaluation FID et déploiement d'une démo Gradio sur
HuggingFace Spaces.

## Structure du dépôt

```
.
├── data/
│   ├── README.md                    # guide de collecte + licences
│   ├── wikimedia_commons_downloader.py
│   ├── prepare_dataset.py           # resize/crop/nettoyage
│   └── raw/{batik,kente,bogolan,ndebele}/   # images brutes par style
├── scripts/
│   ├── setup_env.sh                 # installation + récupération du script d'entraînement
│   ├── train_lora.sh                # lance l'entraînement LoRA pour un style donné
│   ├── generate.py                  # génération d'images (qualitatif + éval)
│   └── evaluate_fid.py              # FID + CLIP score
├── app/
│   ├── app.py                       # application Gradio (multi-style)
│   ├── requirements.txt
│   └── README.md                    # carte HF Space (front-matter YAML)
├── notebooks/
│   └── colab_training.ipynb         # variante Google Colab (GPU gratuit)
├── report/
│   └── rapport_technique.md         # squelette du rapport (structure imposée §7.3)
└── requirements.txt
```

## Quickstart

### 1. Environnement

```bash
pip install -r requirements.txt
bash scripts/setup_env.sh        # clone le script officiel diffusers train_dreambooth_lora.py
accelerate config default        # à faire une fois par machine
```

Sans GPU local, utilisez `notebooks/colab_training.ipynb` sur Google Colab (T4 gratuit
suffit pour du LoRA en résolution 512, SD 1.5).

### 2. Collecte des données

Voir [data/README.md](data/README.md) pour les sources (Wikimedia Commons, musées en
open access) et les critères (10-20 images/style minimum, licence libre, attribution
conservée pour le rapport).

```bash
python data/wikimedia_commons_downloader.py --category "Kente cloth" --style kente --limit 25
python data/prepare_dataset.py --style kente --resolution 512
```

Répétez pour `batik`, `bogolan`, `ndebele` (ou les catégories retenues par l'équipe).

### 3. Entraînement LoRA (un style = un token déclencheur)

```bash
bash scripts/train_lora.sh \
  --style kente \
  --trigger "sks kente art" \
  --instance-dir data/raw/kente/processed \
  --output-dir outputs/lora-kente \
  --max-steps 800 \
  --resolution 512 \
  --learning-rate 1e-4
```

Répétez pour chaque style choisi (un adaptateur LoRA distinct par style, quelques Mo
chacun — cf. principe DreamBooth/LoRA du sujet).

### 4. Génération & évaluation

```bash
python scripts/generate.py --lora outputs/lora-kente --trigger "sks kente art" \
  --prompts prompts_eval.txt --out samples/kente

python scripts/evaluate_fid.py --real data/raw/kente/processed --fake samples/kente
```

### 5. Application Gradio

```bash
cd app && python app.py
```

Puis déploiement sur HuggingFace Spaces (voir `app/README.md` pour le front-matter, et
`huggingface_hub` pour pousser les poids LoRA vers un modèle privé/public sur le Hub).

## Feuille de route (3 semaines, ~30h/équipe)

| Semaine | Livrable |
|---|---|
| 13 | Dataset collecté et nettoyé (2-4 styles), validation du sujet, 1er entraînement LoRA test |
| 14 | Entraînements finaux, génération d'échantillons, calcul FID, début du rapport |
| 15 | App Gradio déployée sur HF Spaces, rapport finalisé, soutenance |

## Grille d'évaluation visée (§7.5 du cours)

- Code & implémentation : 12 pts (lisibilité/PEP8, modèle entraîné fonctionnel, app Gradio
  déployée, reproductibilité — seeds + README)
- Rapport : 8 pts (rigueur, résultats/métriques, rédaction)
- Soutenance : 5 pts
- Bonus : technique hors-cours (+2), dataset original collecté (+1), éval humaine
  formelle (+1)

## Notes éthiques

L'art traditionnel africain relève de patrimoines culturels vivants. Le rapport doit
inclure une discussion sur l'attribution des sources, le risque d'appropriation
culturelle par un modèle génératif, et les limites d'usage commercial des images
produites (cf. section Analyse/Limitations du rapport).

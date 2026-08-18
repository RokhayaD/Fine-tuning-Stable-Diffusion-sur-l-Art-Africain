<!--
Structure imposée (§7.3 du sujet). Les longueurs entre parenthèses sont des cibles,
pas des limites strictes. Convertir en PDF (LaTeX/Word/Typst) pour le rendu final.
-->

# Fine-tuning de Stable Diffusion sur l'Art Traditionnel Africain

**Équipe :** _(noms, matricules)_
**Sujet :** 7.2.2 — Fine-tuning Stable Diffusion sur l'Art Africain
**Cours :** Modèles Génératifs, Master IA — Chapitre 7, Projet Final

---

## 1. Introduction (1 page)

- Problème : rareté des modèles génératifs capables de produire des styles d'art
  traditionnel africain (kente, bogolan, batik, Ndebele) faute de données
  d'entraînement dans les corpus généralistes.
- Motivation : valorisation du patrimoine culturel, outil de création assisté pour
  designers/artistes, cas d'étude pédagogique du fine-tuning efficace en paramètres.
- Contributions de l'équipe : dataset curé (styles retenus, taille), choix
  LoRA/DreamBooth, évaluation FID/CLIP, démo Gradio déployée.

## 2. État de l'art (2 pages)

Références clés à couvrir (voir liste en fin de document) :

- Modèles de diffusion latents : Rombach et al. 2022 (Stable Diffusion), Ho et al. 2020
  (DDPM), Song et al. 2021 (DDIM).
- Personnalisation/adaptation légère : Ruiz et al. 2022 (DreamBooth), Hu et al. 2021
  (LoRA), Gal et al. 2022 (Textual Inversion), Han et al. 2023 (SVDiff) le cas échéant.
- Travaux connexes sur les styles artistiques/culturels avec des modèles de diffusion,
  et discussion critique du risque d'appropriation culturelle par les modèles
  génératifs entraînés sur du patrimoine.
- Justification du choix LoRA vs DreamBooth complet vs Textual Inversion pour ce
  contexte (peu de données, budget de calcul limité, plusieurs styles à gérer).

## 3. Méthode (3 pages)

- **Architecture** : Stable Diffusion (v1.5 ou XL — préciser lequel et pourquoi),
  U-Net + VAE + text encoder CLIP ; schéma de l'injection des matrices LoRA
  (rang, emplacement — cross-attention, projections Q/K/V).
- **Objectif d'entraînement** : rappeler la loss de diffusion (prédiction du bruit,
  simplified variational bound), formule mathématique complète avec notations.
- **Implémentation** : token déclencheur par style, prompt d'instance
  (`"a photo in <token> style"`), prior preservation loss (utilisée ou non — justifier),
  script utilisé (`diffusers/train_dreambooth_lora.py`), infrastructure (Colab T4 /
  GPU local — préciser).
- **Hyperparamètres** : résolution, rang LoRA, taux d'apprentissage, nombre de pas,
  batch size effectif (avec accumulation de gradient), scheduler, seed. Justifier
  chaque choix (référence à la littérature ou à des essais préliminaires).

## 4. Expériences (3 pages)

- **Dataset** : nombre d'images par style, sources (Wikimedia Commons / musées open
  access), méthode de nettoyage, exemples visuels du dataset brut vs préparé.
- **Protocole d'évaluation** : FID (real vs generated, taille des échantillons), CLIP
  score (adéquation prompt/image), évaluation humaine si réalisée (bonus +1 pt —
  protocole, nombre d'évaluateurs, grille de notation).
- **Résultats quantitatifs** : tableau FID/CLIP par style, comparaison avec le modèle
  de base non fine-tuné (baseline).
- **Résultats qualitatifs** : grilles d'images générées par style et par prompt,
  comparaison à différentes guidance scales / nombre d'étapes.

## 5. Analyse (1-2 pages)

- **Ablations** : effet du rang LoRA, du nombre de pas d'entraînement, avec/sans prior
  preservation, taille du dataset (si testé à plusieurs tailles).
- **Cas d'échec** : sur-apprentissage (répétition du dataset), perte de cohérence
  sémantique aux fortes guidance scales, mode collapse éventuel.
- **Limitations** : taille du dataset, biais de représentation (styles/régions
  sous-représentés), risques d'appropriation culturelle et d'usage commercial non
  souhaité, absence de validation par des porteurs du patrimoine concerné.

## 6. Conclusion (0.5 page)

- Synthèse des résultats, réponse à la question de recherche initiale.
- Perspectives : styles additionnels, échelle SDXL, retour de la communauté
  artistique, ControlNet pour du contrôle structurel.

## 7. Références (≥ 10 papiers académiques)

1. Rombach, R. et al. (2022). *High-Resolution Image Synthesis with Latent Diffusion
   Models.* CVPR.
2. Ho, J., Jain, A., Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models.*
   NeurIPS.
3. Song, J., Meng, C., Ermon, S. (2021). *Denoising Diffusion Implicit Models.* ICLR.
4. Ruiz, N. et al. (2022). *DreamBooth: Fine Tuning Text-to-Image Diffusion Models for
   Subject-Driven Generation.* arXiv:2208.12242.
5. Hu, E. J. et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.*
   arXiv:2106.09685.
6. Gal, R. et al. (2022). *An Image is Worth One Word: Personalizing Text-to-Image
   Generation using Textual Inversion.* arXiv:2208.01618.
7. Radford, A. et al. (2021). *Learning Transferable Visual Models From Natural
   Language Supervision (CLIP).* ICML.
8. Heusel, M. et al. (2017). *GANs Trained by a Two Time-Scale Update Rule Converge to
   a Local Nash Equilibrium (FID).* NeurIPS.
9. Saharia, C. et al. (2022). *Photorealistic Text-to-Image Diffusion Models with Deep
   Language Understanding (Imagen).* NeurIPS.
10. Podell, D. et al. (2023). *SDXL: Improving Latent Diffusion Models for
    High-Resolution Image Synthesis.* arXiv:2307.01952.
11. _(à compléter : article(s) sur l'appropriation culturelle / éthique de l'IA
    générative appliquée au patrimoine)._
12. _(à compléter : article(s) de référence sur l'art traditionnel africain étudié —
    ethnographie/histoire de l'art)._

---

## Annexes (optionnel)

- Détail des hyperparamètres complets (fichier de config / commande exacte).
- Lien du dépôt GitHub, lien du Space HuggingFace.
- Captures d'écran de l'application Gradio.

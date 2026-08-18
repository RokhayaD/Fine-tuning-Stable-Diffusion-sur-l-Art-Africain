---
title: African Art Stable Diffusion
emoji: 🎨
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: creativeml-openrail-m
---

# Génération d'Art Africain Traditionnel — Stable Diffusion + LoRA

Démo Gradio pour le projet final "Modèles Génératifs" (Master IA) — fine-tuning de
Stable Diffusion sur des styles d'art traditionnel africain (kente, bogolan, batik,
Ndebele) via LoRA.

## Déploiement sur HuggingFace Spaces

1. Créer un Space (SDK: Gradio) sur huggingface.co/new-space.
2. Pousser les poids LoRA entraînés (`outputs/lora-<style>/`) vers un dépôt de modèle
   HF, ou les copier directement dans le Space.
3. Copier `app.py` et `requirements.txt` à la racine du Space (ce `README.md` sert de
   carte du Space, gardez son en-tête YAML).
4. Adapter le dictionnaire `STYLES` dans `app.py` pour pointer vers les chemins/repos
   HF réels des LoRA entraînés.
5. Push : `git push` vers le remote du Space (ou upload via l'interface web).

#!/usr/bin/env bash
# Lance un entraînement LoRA DreamBooth pour UN style (un token déclencheur = un style).
# Répéter cette commande pour chaque style (batik, kente, bogolan, ndebele...).
#
# Usage:
#   bash scripts/train_lora.sh \
#     --style kente \
#     --trigger "sks kente art" \
#     --instance-dir data/raw/kente/processed \
#     --output-dir outputs/lora-kente \
#     --max-steps 800 \
#     --resolution 512 \
#     --learning-rate 1e-4
set -e

MODEL_NAME="stable-diffusion-v1-5/stable-diffusion-v1-5"
RESOLUTION=512
MAX_STEPS=800
LEARNING_RATE=1e-4
RANK=16

while [[ $# -gt 0 ]]; do
  case "$1" in
    --style) STYLE="$2"; shift 2 ;;
    --trigger) TRIGGER="$2"; shift 2 ;;
    --instance-dir) INSTANCE_DIR="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --resolution) RESOLUTION="$2"; shift 2 ;;
    --learning-rate) LEARNING_RATE="$2"; shift 2 ;;
    --rank) RANK="$2"; shift 2 ;;
    --model) MODEL_NAME="$2"; shift 2 ;;
    *) echo "Argument inconnu: $1"; exit 1 ;;
  esac
done

: "${STYLE:?--style est requis (ex: kente)}"
: "${TRIGGER:?--trigger est requis (ex: \"sks kente art\")}"
: "${INSTANCE_DIR:=data/raw/$STYLE/processed}"
: "${OUTPUT_DIR:=outputs/lora-$STYLE}"

if [ ! -f diffusers_examples/train_dreambooth_lora.py ]; then
  echo "Script d'entraînement introuvable. Lancez d'abord: bash scripts/setup_env.sh"
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

accelerate launch diffusers_examples/train_dreambooth_lora.py \
  --pretrained_model_name_or_path="$MODEL_NAME" \
  --instance_data_dir="$INSTANCE_DIR" \
  --output_dir="$OUTPUT_DIR" \
  --instance_prompt="a photo in $TRIGGER style" \
  --resolution=$RESOLUTION \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --learning_rate=$LEARNING_RATE \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=$MAX_STEPS \
  --rank=$RANK \
  --mixed_precision="fp16" \
  --gradient_checkpointing \
  --use_8bit_adam \
  --checkpointing_steps=200 \
  --seed=42 \
  --validation_prompt="a village landscape in $TRIGGER style" \
  --num_validation_images=4 \
  --validation_epochs=50 \
  --report_to="tensorboard"

echo "Terminé. Poids LoRA dans $OUTPUT_DIR/ (fichier pytorch_lora_weights.safetensors)."

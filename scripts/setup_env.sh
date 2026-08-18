#!/usr/bin/env bash
# Installe les dépendances et récupère le script officiel diffusers pour
# l'entraînement DreamBooth/LoRA (train_dreambooth_lora.py), évitant de
# recoder une boucle d'entraînement (mixed precision, xformers, checkpointing...).
set -e

pip install -q -r requirements.txt
# Colab préinstalle parfois un torchao trop ancien pour le peft actuel, et le
# resolver pip le retélécharge dans cette même vieille version malgré "-U" (une
# autre dépendance le repin). On ne l'utilise pas (pas de quantization) : le
# désinstaller complètement fait que peft saute proprement la vérification au
# lieu de lever une erreur sur une version incompatible.
pip uninstall -y -q torchao 2>/dev/null || true

# Le script d'exemple doit provenir du MÊME tag que la version de diffusers
# réellement installée : "main" exige un diffusers installé "from source" (échoue
# avec check_min_version sur une install pip stable), et un vieux tag pinné peut
# entraîner en retour des dépendances (peft, etc.) obsolètes. On détecte donc la
# version installée et on récupère le script depuis le tag correspondant exact.
DIFFUSERS_VERSION=$(python -c "import diffusers; print(diffusers.__version__)")
DIFFUSERS_REF="v${DIFFUSERS_VERSION}"
TARGET_DIR="diffusers_examples"

if [ ! -f "$TARGET_DIR/train_dreambooth_lora.py" ]; then
  mkdir -p "$TARGET_DIR"
  echo "diffusers installé: $DIFFUSERS_VERSION -> récupération du script depuis le tag $DIFFUSERS_REF"
  curl -sSL -o "$TARGET_DIR/train_dreambooth_lora.py" \
    "https://raw.githubusercontent.com/huggingface/diffusers/$DIFFUSERS_REF/examples/dreambooth/train_dreambooth_lora.py"
  # NB: on ne pip install PAS le requirements.txt de cet exemple : il pin souvent
  # d'anciennes versions (ex. peft==0.7.0) qui cassent le diffusers déjà installé
  # (qui exige peft>=0.17). Nos propres versions (requirements.txt racine) suffisent.
fi

echo "OK. Lancez ensuite: accelerate config default"

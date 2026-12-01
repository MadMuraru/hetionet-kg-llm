#!/usr/bin/env bash
# Rulare completa pe un pod RunPod: toate modelele pe ACELASI GPU, unul dupa altul.
#   bash run_all.sh                                  # cele 4 modele implicite
#   MODELS="llama3:latest qwen3:4b" bash run_all.sh  # doar unele
# Are nevoie in acelasi folder de: 05_run_ollama.py, prompts.jsonl
# Reia de unde a ramas daca e intrerupt (05 sare peste apelurile deja facute).
# La final: results.tar.gz (results_*.jsonl + hardware.txt) de descarcat pe laptop.
set -euo pipefail
cd "$(dirname "$0")"

MODELS="${MODELS:-llama3:latest llama3.2:latest qwen3:4b deepseek-r1:8b}"

# modelele pe volumul persistent, daca exista (discul containerului e mic)
if [ -d /workspace ]; then export OLLAMA_MODELS=/workspace/ollama_models; mkdir -p "$OLLAMA_MODELS"; fi

if ! command -v ollama >/dev/null; then
  if command -v apt-get >/dev/null; then apt-get update -qq && apt-get install -y -qq curl zstd >/dev/null; fi
  curl -fsSL https://ollama.com/install.sh | sh
fi

# pe RunPod nu exista systemd: pornim serverul de mana
if ! curl -s localhost:11434/api/version >/dev/null; then
  nohup ollama serve > ollama.log 2>&1 &
fi
until curl -s localhost:11434/api/version >/dev/null; do sleep 1; done

# hardware-ul si versiunile, pentru tabelul din lucrare
{
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  ollama --version
  python3 --version
} | tee hardware.txt

for m in $MODELS; do
  echo "=== $m ==="
  ollama pull "$m"
  python3 05_run_ollama.py "$m"
done

# ID-urile exacte ale modelelor rulate
ollama list | tee -a hardware.txt

tar czf results.tar.gz results_*.jsonl hardware.txt
echo "GATA -> $(pwd)/results.tar.gz"

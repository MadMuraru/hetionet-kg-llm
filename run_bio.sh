#!/usr/bin/env bash
# Modele biomedicale pe ACELASI pod, dupa ce se termina run_all.sh. Aceleasi setari (05: temperature 0, seed 0).
#   nohup bash run_bio.sh > bio.log 2>&1 &
# Descarca/creeaza modelele imediat, apoi asteapta run_all.sh si ruleaza 05 pentru fiecare.
cd /workspace
log() { echo "[bio $(date -u +%H:%M:%S)] $*"; }

hf_file() {  # $1 = repo HuggingFace -> numele fisierului Q5_K_M (fara mmproj)
  curl -s "https://huggingface.co/api/models/$1" | python3 -c "import sys,json; print([s['rfilename'] for s in json.load(sys.stdin)['siblings'] if 'Q5_K_M' in s['rfilename'] and 'mmproj' not in s['rfilename']][0])"
}

from_hf() {  # $1 = repo HuggingFace, $2 = numele modelului in Ollama
  f=$(hf_file "$1") || return 1
  log "descarc $1/$f"
  curl -fL -C - -o "$f" "https://huggingface.co/$1/resolve/main/$f" || return 1
  echo "FROM ./$f" > "Modelfile.$2"
  ollama create "$2" -f "Modelfile.$2" || return 1
  echo "$2  <-  $1/$f" >> bio_models.txt
  sha256sum "$f" >> bio_models.txt
}

MED=medgemma:4b
if ollama pull "$MED"; then
  echo "$MED  <-  biblioteca Ollama" >> bio_models.txt
else
  MED=medgemma-4b
  from_hf unsloth/medgemma-4b-it-GGUF "$MED" || { log "ESEC medgemma"; MED=; }
fi

BIO=biomistral-7b
from_hf MaziyarPanahi/BioMistral-7B-GGUF "$BIO" || { log "ESEC biomistral"; BIO=; }

log "modele pregatite: $MED $BIO ; astept run_all.sh"
while pgrep -f run_all.sh > /dev/null; do sleep 30; done

for m in $MED $BIO; do
  log "=== $m ==="
  python3 05_run_ollama.py "$m"
done

{
  echo "--- modele biomedicale $(date -u +%Y-%m-%dT%H:%M:%SZ) ---"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  ollama --version
  ollama list
  cat bio_models.txt 2>/dev/null
  for m in $MED $BIO; do
    echo "## template $m"
    ollama show "$m" --template
    echo "## parameters $m"
    ollama show "$m" --parameters
  done
} >> hardware.txt

tar czf results.tar.gz results_*.jsonl hardware.txt
log "GATA BIO"

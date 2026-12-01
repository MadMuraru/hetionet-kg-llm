#!/usr/bin/env bash
# Control de anonimizare + reluarea deepseek-r1:8b, pe ACELASI pod (H200). 05 ramane cu temperature 0, seed 0.
#   nohup bash run_anon.sh > anon.log 2>&1 &
# Doua fluxuri in paralel, pe modele diferite (serverul Ollama e cel pornit de run_all.sh, neschimbat):
#   A: deepseek-r1:8b cu num_ctx 8192 si num_predict 2048, pe prompts.jsonl, apoi pe prompts_anon.jsonl
#   B: cele 5 modele deja rulate, pe prompts_anon.jsonl, cu aceleasi setari ca la rularea reala
cd /workspace
log() { echo "[anon $(date -u +%H:%M:%S)] $*"; }
run() {  # 05 reia de unde a ramas; la o eroare (ex. HTTP 500 de la Ollama) il repornim
  for i in $(seq 1 30); do python3 05_run_ollama.py "$@" && return 0; log "RETRY $i: $*"; sleep 5; done
  log "ESEC: $*"; return 1
}

python3 -c "import networkx" 2>/dev/null || pip install -q networkx==3.4.2 || pip install -q --break-system-packages networkx==3.4.2
python3 04_make_prompts.py --anonymize > anon_04.log 2>&1 || { log "ESEC 04 --anonymize"; exit 1; }
sha256sum -c > anon_sha_check.txt 2>&1 <<SUMS || { log "ESEC: prompts_anon.jsonl / anon_map.json difera de cele de pe laptop"; exit 1; }
c96354fa34404a78f3084e84831c72b675928851f9cfc514a56a0c8912c3a6f4  prompts_anon.jsonl
3c0cd55456e16c942d3aaa367d7ddefa0896c48413fe355ae4be96ec8fffdab8  anon_map.json
SUMS
log "prompts_anon.jsonl si anon_map.json identice cu cele de pe laptop"

( run deepseek-r1:8b --num_ctx 8192 --num_predict 2048
  run deepseek-r1:8b --num_ctx 8192 --num_predict 2048 --prompts prompts_anon.jsonl --tag anon
  log "GATA A" ) > anon_A.log 2>&1 &
( for m in llama3:latest llama3.2:latest medgemma:4b biomistral-7b qwen3:4b; do
    log "=== $m anon ==="; run "$m" --prompts prompts_anon.jsonl --tag anon
  done
  log "GATA B" ) > anon_B.log 2>&1 &
wait

{
  echo "--- control anonimizare + reluare deepseek $(date -u +%Y-%m-%dT%H:%M:%SZ) ---"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  ollama --version
  echo "deepseek-r1:8b (real si anon): options num_ctx=8192, num_predict=2048, temperature=0, seed=0"
  echo "  rularea veche, partiala (num_predict 4096, num_ctx implicit), e in old_runs/ si nu intra in evaluare"
  echo "llama3, llama3.2, qwen3:4b, medgemma:4b, biomistral-7b (anon): aceleasi setari ca la rularea reala"
  echo "fluxurile A (deepseek) si B (celelalte) au rulat in paralel pe acelasi GPU: 'seconds' nu e comparabil cu rularile anterioare"
  sha256sum prompts.jsonl prompts_anon.jsonl anon_map.json 04_make_prompts.py 05_run_ollama.py 06_evaluate.py
  ollama list
} >> hardware.txt
python3 06_evaluate.py > eval_final.txt 2>&1
tar czf results.tar.gz results_*.jsonl hardware.txt anon_map.json eval_final.txt old_runs
log "GATA ANON"

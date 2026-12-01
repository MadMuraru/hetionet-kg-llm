"""Pasul 5: ruleaza prompt-urile prin Ollama (local sau pe GPU-ul inchiriat).
    python 05_run_ollama.py llama3:latest
    python 05_run_ollama.py qwen3:4b --limit 20      # test rapid
    python 05_run_ollama.py llama3:latest --prompts prompts_anon.jsonl --tag anon   # -> results_llama3_latest_anon.jsonl
    python 05_run_ollama.py deepseek-r1:8b --num_ctx 8192 --num_predict 2048
Scrie data/results_<model>[_<tag>].jsonl; reia de unde a ramas daca e intrerupt."""
from pathlib import Path
BASE = Path(__file__).resolve().parent   # folderul in care se afla scriptul si datele
import json, sys, os, re, time, argparse, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--host', default='http://localhost:11434'); ap.add_argument('--num_predict', type=int, default=0)
ap.add_argument('--prompts', default='prompts.jsonl', help='fisierul de prompt-uri (din folderul scriptului)')
ap.add_argument('--tag', default='', help='sufix la numele fisierului de rezultate: results_<model>_<tag>.jsonl')
ap.add_argument('--num_ctx', type=int, default=0, help='daca e dat, se trimite ca options.num_ctx (altfel implicitul Ollama)')
a = ap.parse_args()

reasoning = any(k in a.model.lower() for k in ('qwen3', 'deepseek-r1', 'r1'))
num_predict = a.num_predict or (4096 if reasoning else 64)
options = {'temperature': 0, 'seed': 0, 'num_predict': num_predict}
if a.num_ctx: options['num_ctx'] = a.num_ctx
out_path = BASE / f'results_{a.model.replace(":", "_").replace("/", "_")}{"_" + a.tag if a.tag else ""}.jsonl'

done = set()
if os.path.exists(out_path):
    for l in open(out_path): r = json.loads(l); done.add((r['case_id'], r['arm'], r['order']))

def call(prompt):
    body = json.dumps({'model': a.model, 'prompt': prompt, 'stream': False, 'options': options}).encode()
    req = urllib.request.Request(a.host + '/api/generate', data=body, headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())['response']

def parse(text, candidates, truth):
    """-> (answer, status, off_list_truth, text_curat). Parserul ramane strict (fara fuzzy match).
    status: 'ok'       = un candidat din lista (primul mentionat in raspuns)
            'off_list' = raspuns dat, dar niciun candidat din lista nu apare in el
            'empty'    = fara raspuns (text gol sau <think> neterminat)
    off_list_truth: raspunsul din afara listei contine o boala din adevarul ascuns."""
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    if not text or '<think>' in text: return None, 'empty', False, text
    low = text.lower()
    hits = [(low.find(c.lower()), c) for c in candidates if c.lower() in low]
    if hits: return min(hits)[1], 'ok', False, text
    return None, 'off_list', any(t.lower() in low for t in truth), text

prompts = [json.loads(l) for l in open(BASE / a.prompts)]
if a.limit: prompts = prompts[:a.limit]
print(f'{a.model}: {a.prompts} -> {out_path.name}, options = {options}')
t0 = time.time(); n = 0
with open(out_path, 'a') as f:
    for p in prompts:
        key = (p['case_id'], p['arm'], p['order'])
        if key in done: continue
        t = time.time(); raw = call(p['prompt']); dt = time.time() - t
        ans, status, off_truth, text = parse(raw, p['candidates'], p['truth'])
        # 'correct' ramane strict: un raspuns din afara listei e gresit, chiar daca e adevarul
        f.write(json.dumps({'model': a.model, 'case_id': p['case_id'], 'arm': p['arm'], 'order': p['order'],
                            'truth': p['truth'], 'answer': ans, 'correct': ans in p['truth'] if ans else False,
                            'status': status, 'off_list_truth': off_truth, 'text': text[:300],
                            'raw': raw[:2000], 'seconds': round(dt, 2)}) + '\n'); f.flush()
        n += 1
        if n % 25 == 0: print(f'{n} apeluri, {time.time()-t0:.0f}s, ultimul: {p["arm"]} -> {ans}')
print(f'gata: {n} apeluri noi in {time.time()-t0:.0f}s -> {out_path}')

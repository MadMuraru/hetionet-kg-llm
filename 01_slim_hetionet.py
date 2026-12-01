"""Pasul 1: extrage din Hetionet doar ce ne trebuie pentru task-ul de repurposing.
Noduri: Compound, Disease, Gene.  Relatii: resembles, treats, palliates, binds.
Output: data/hetionet_slim.json (mic, se incarca in <1s)."""
from pathlib import Path
BASE = Path(__file__).resolve().parent   # folderul in care se afla scriptul si datele
import bz2, json, collections

SRC = BASE / 'hetionet-v1.0.json.bz2'
OUT = BASE / 'hetionet_slim.json'

KEEP_NODES = {'Compound', 'Disease', 'Gene'}
KEEP_EDGES = {'resembles', 'treats', 'palliates', 'binds'}

d = json.load(bz2.open(SRC, 'rt'))

nodes = {}
for n in d['nodes']:
    if n['kind'] in KEEP_NODES:
        nid = f"{n['kind']}::{n['identifier']}"
        nodes[nid] = {'kind': n['kind'], 'name': n['name']}

edges = []
for e in d['edges']:
    if e['kind'] not in KEEP_EDGES:
        continue
    s = f"{e['source_id'][0]}::{e['source_id'][1]}"
    t = f"{e['target_id'][0]}::{e['target_id'][1]}"
    if s in nodes and t in nodes:
        edges.append({'s': s, 'r': e['kind'], 't': t})

# pastram doar genele care apar in vreo muchie 'binds' (restul sunt balast)
used = {e['s'] for e in edges} | {e['t'] for e in edges}
nodes = {k: v for k, v in nodes.items() if v['kind'] != 'Gene' or k in used}

json.dump({'nodes': nodes, 'edges': edges}, open(OUT, 'w'))
print('nodes:', collections.Counter(v['kind'] for v in nodes.values()))
print('edges:', collections.Counter(e['r'] for e in edges))
print('saved', OUT)

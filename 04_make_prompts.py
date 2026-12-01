"""Pasul 4: genereaza prompt-urile pentru cele 3 brate, pe cazurile din varianta A (resembles only).
  arm = llm_only   : doar numele compusului + lista de candidati (fara scoruri, fara dovezi din graf)
  arm = graph_only : nu e prompt, e ranking-ul PageRank (se evalueaza direct)
  arm = graph_llm  : candidatii cu rang, scor si compusii-suport, in 3 ordini (canonic + 2 shuffle)
Output: data/cases.jsonl (un caz = un rand) si data/prompts.jsonl (un apel LLM = un rand).

    python 04_make_prompts.py --anonymize
Control de anonimizare: fiecare nume de compus devine CMP-NNN si fiecare nume de boala DIS-NN (o singura mapare
globala, determinista, in ordine alfabetica). Scrie anon_map.json si prompts_anon.jsonl; cases.jsonl si prompts.jsonl
NU sunt rescrise. Prompt-urile raman altfel identice: aceleasi cazuri, aceleasi ordini (seed 42), aceleasi ranguri,
scoruri si text; se schimba doar numele (inclusiv in campurile 'truth' si 'candidates', ca parserul din 05 sa mearga)."""
from pathlib import Path
BASE = Path(__file__).resolve().parent   # folderul in care se afla scriptul si datele
import json, random, argparse
import networkx as nx

ap = argparse.ArgumentParser()
ap.add_argument('--anonymize', action='store_true', help='scrie anon_map.json + prompts_anon.jsonl (nume -> CMP-NNN / DIS-NN)')
args = ap.parse_args()

random.seed(42)
N_ORDERS = 3

D = json.load(open(BASE / 'hetionet_slim.json'))
nodes, edges = D['nodes'], D['edges']
G = nx.Graph()
for nid, n in nodes.items():
    if n['kind'] != 'Gene': G.add_node(nid, **n)
for e in edges:
    if e['r'] in ('resembles', 'treats', 'palliates'): G.add_edge(e['s'], e['t'], r=e['r'])
name = lambda nid: nodes[nid]['name']

def focal_graph(q):
    truth = {v for v in G[q] if G[q][v]['r'] == 'treats'}
    F = nx.Graph(); F.add_node(q)
    sims = [v for v in G[q] if G[q][v]['r'] == 'resembles']
    for c in sims:
        F.add_edge(q, c, r='resembles')
        for v in G[c]:
            if G[c][v]['r'] in ('treats', 'palliates'): F.add_edge(c, v, r=G[c][v]['r'])
    for n in F: F.nodes[n].update(G.nodes[n])
    return F, truth, sims

def build_case(q):
    F, truth, sims = focal_graph(q)
    cands = [n for n in F if F.nodes[n]['kind'] == 'Disease']
    if not truth or len(cands) < 3: return None
    ppr = nx.pagerank(F, personalization={q: 1.0})
    ranked = sorted(cands, key=lambda d: (-round(ppr[d], 6), name(d)))   # tie-break determinist: scor, apoi nume
    return {
        'case_id': q, 'query': name(q),
        'similar': [name(c) for c in sims],
        'truth': sorted(name(t) for t in truth),
        'candidates': [{'rank': i, 'disease': name(d), 'score': round(ppr[d], 4),
                        'support': sorted(name(c) for c in F[d] if F.nodes[c]['kind'] == 'Compound')}
                       for i, d in enumerate(ranked, 1)],
    }

TAIL = ("\nBased on the information above, which single disease is the most likely indication "
        "for the query compound? Answer with the disease name only, exactly as written in the list.")

def prompt_llm_only(c, order):
    lines = '\n'.join(f'- {x["disease"]}' for x in order)
    return (f"Query compound: {c['query']}.\n\nCandidate diseases (listed in no particular order):\n{lines}\n" + TAIL)

def prompt_graph_llm(c, order):
    sims = ', '.join(c['similar'])
    lines = '\n'.join(f'- {x["disease"]} (rank {x["rank"]} by graph centrality, score {x["score"]:.4f}): '
                      f'treated by {len(x["support"])} similar compound(s): {", ".join(x["support"])}' for x in order)
    return (f"Query compound: {c['query']}.\nIn a biomedical knowledge graph it is structurally similar to: {sims}.\n\n"
            f"Each candidate disease below is annotated with its personalized-PageRank rank and score computed from the graph, "
            f"and with the similar compounds that treat it. The candidates are listed in no particular order.\n\n"
            f"Candidate diseases:\n{lines}\n" + TAIL)

cases, prompts, case_orders = [], [], []
for q in G:
    if G.nodes[q]['kind'] != 'Compound': continue
    c = build_case(q)
    if not c: continue
    cases.append(c)
    orders = [list(c['candidates'])]                       # order 0 = canonic, sortat dupa scor
    for k in range(1, N_ORDERS):
        o = list(c['candidates']); random.shuffle(o); orders.append(o)
    case_orders.append((c, orders))
    for k, o in enumerate(orders):
        prompts.append({'case_id': q, 'arm': 'graph_llm', 'order': k, 'truth': c['truth'],
                        'candidates': [x['disease'] for x in c['candidates']], 'prompt': prompt_graph_llm(c, o)})
        prompts.append({'case_id': q, 'arm': 'llm_only', 'order': k, 'truth': c['truth'],
                        'candidates': [x['disease'] for x in c['candidates']], 'prompt': prompt_llm_only(c, o)})

if args.anonymize:
    # prompt-urile reale regenerate acum trebuie sa fie exact cele din prompts.jsonl (aceleasi cazuri si ordini)
    if (BASE / 'prompts.jsonl').exists():
        assert [json.loads(l) for l in open(BASE / 'prompts.jsonl')] == prompts, \
            'prompts.jsonl de pe disc difera de cel regenerat: setul anonimizat nu ar corespunde celui real'
    comp = sorted({n for c in cases for n in [c['query']] + c['similar'] + [s for x in c['candidates'] for s in x['support']]})
    dis = sorted({n for c in cases for n in c['truth'] + [x['disease'] for x in c['candidates']]})
    wc, wd = max(3, len(str(len(comp)))), max(2, len(str(len(dis))))   # latime fixa: niciun cod nu e prefixul altuia
    amap = {'compound': {n: f'CMP-{i:0{wc}d}' for i, n in enumerate(comp, 1)},
            'disease': {n: f'DIS-{i:0{wd}d}' for i, n in enumerate(dis, 1)}}
    C, Dz = amap['compound'].__getitem__, amap['disease'].__getitem__
    anon_cand = lambda x: {**x, 'disease': Dz(x['disease']), 'support': [C(s) for s in x['support']]}
    prompts_anon = []
    for c, orders in case_orders:
        ca = {**c, 'query': C(c['query']), 'similar': [C(s) for s in c['similar']],
              'truth': [Dz(t) for t in c['truth']], 'candidates': [anon_cand(x) for x in c['candidates']]}
        for k, o in enumerate(orders):
            oa = [anon_cand(x) for x in o]
            for arm, make in (('graph_llm', prompt_graph_llm), ('llm_only', prompt_llm_only)):
                prompts_anon.append({'case_id': c['case_id'], 'arm': arm, 'order': k, 'truth': ca['truth'],
                                     'candidates': [x['disease'] for x in ca['candidates']], 'prompt': make(ca, oa)})
    with open(BASE / 'anon_map.json', 'w', newline='\n') as f: json.dump(amap, f, indent=1)
    with open(BASE / 'prompts_anon.jsonl', 'w', newline='\n') as f:
        for p in prompts_anon: f.write(json.dumps(p) + '\n')
    print(f'anonimizat: {len(comp)} compusi -> CMP-, {len(dis)} boli -> DIS-   prompt-uri: {len(prompts_anon)}')
    ex = next(p for p in prompts_anon if p['arm'] == 'graph_llm' and p['order'] == 0 and p['case_id'] == 'Compound::DB00709')
    print('\n=== EXEMPLU graph_llm anonimizat (Lamivudine, ordine canonica) ===\n' + ex['prompt'])
    raise SystemExit

with open(BASE / 'cases.jsonl', 'w') as f:
    for c in cases: f.write(json.dumps(c) + '\n')
with open(BASE / 'prompts.jsonl', 'w') as f:
    for p in prompts: f.write(json.dumps(p) + '\n')
print(f'cazuri: {len(cases)}   prompt-uri: {len(prompts)}  ({len(prompts)//len(cases)} per caz)')
ex = next(p for p in prompts if p['arm'] == 'graph_llm' and p['order'] == 0 and p['case_id'] == 'Compound::DB00709')
print('\n=== EXEMPLU graph_llm (Lamivudine, ordine canonica) ===\n' + ex['prompt'])
ex = next(p for p in prompts if p['arm'] == 'llm_only' and p['case_id'] == 'Compound::DB00709')
print('\n=== EXEMPLU llm_only ===\n' + ex['prompt'])

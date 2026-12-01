"""Pasul 3: bratul 'graf singur' pe toti compusii eligibili.
Doua variante de subgraf focal:
  A) resembles  : query -resembles-> compus -treats-> boala
  B) resembles + binds : in plus query -binds-> gena <-binds- compus -treats-> boala
Metrici: cat de des e adevarul printre candidati, Hit@1, Hit@3, MRR (pe primul adevar gasit)."""
from pathlib import Path
BASE = Path(__file__).resolve().parent   # folderul in care se afla scriptul si datele
import json, collections
import networkx as nx

D = json.load(open(BASE / 'hetionet_slim.json'))
nodes, edges = D['nodes'], D['edges']
G = nx.Graph()
for nid, n in nodes.items(): G.add_node(nid, **n)
for e in edges: G.add_edge(e['s'], e['t'], r=e['r'])
name = lambda nid: nodes[nid]['name']

def focal_graph(query, use_genes):
    truth = {v for v in G[query] if G[query][v]['r'] == 'treats'}
    F = nx.Graph(); F.add_node(query, **G.nodes[query])
    bridges = []                       # compusi similari (prin structura sau prin gena comuna)
    for v in G[query]:
        r = G[query][v]['r']
        if r == 'resembles':
            F.add_edge(query, v, r=r); bridges.append(v)
        elif r == 'binds' and use_genes:
            F.add_edge(query, v, r=r)
            for c in G[v]:
                if G.nodes[c]['kind'] == 'Compound' and c != query:
                    F.add_edge(v, c, r='binds'); bridges.append(c)
    for c in set(bridges):
        for v in G[c]:
            if G[c][v]['r'] in ('treats', 'palliates'):
                F.add_edge(c, v, r=G[c][v]['r'])
    for n in F: F.nodes[n].update(G.nodes[n])
    return F, truth

def evaluate(use_genes):
    stats = collections.Counter(); rr = []; sizes = []
    for q in G:
        if G.nodes[q]['kind'] != 'Compound': continue
        F, truth = focal_graph(q, use_genes)
        cands = [n for n in F if F.nodes[n]['kind'] == 'Disease']
        if not truth or len(cands) < 3: continue
        stats['cases'] += 1; sizes.append((F.number_of_nodes(), len(cands)))
        ppr = nx.pagerank(F, personalization={q: 1.0})
        ranked = sorted(cands, key=lambda d: (-round(ppr[d], 6), name(d)))   # tie-break determinist: scor, apoi nume
        hits = [i for i, d in enumerate(ranked, 1) if d in truth]
        if not hits: stats['truth_absent'] += 1; rr.append(0); continue
        stats['hit@1'] += hits[0] == 1; stats['hit@3'] += hits[0] <= 3; rr.append(1 / hits[0])
    n = stats['cases']
    print(f"\n{'B) resembles + binds' if use_genes else 'A) resembles only'}")
    print(f"  cazuri: {n}   noduri/subgraf (media): {sum(s[0] for s in sizes)/n:.1f}   candidati (media): {sum(s[1] for s in sizes)/n:.1f}")
    print(f"  adevarul lipseste din candidati: {stats['truth_absent']/n:.1%}")
    print(f"  Hit@1: {stats['hit@1']/n:.1%}   Hit@3: {stats['hit@3']/n:.1%}   MRR: {sum(rr)/n:.3f}")

evaluate(False); evaluate(True)

"""Pasul 2: un singur subgraf focal, un singur compus.
Schema (identica cu Exp. 2 din Raportul I, dar pe date reale):
  query compound --resembles--> similar compounds --treats/palliates--> candidate diseases
Ground truth = muchiile 'treats' ale compusului query, ASCUNSE din graf.
Ipoteza = ranking PageRank personalizat pornind din query."""
from pathlib import Path
BASE = Path(__file__).resolve().parent   # folderul in care se afla scriptul si datele
import json, sys, random, collections
import networkx as nx

D = json.load(open(BASE / 'hetionet_slim.json'))
nodes, edges = D['nodes'], D['edges']

# graf complet (neorientat), fara gene deocamdata - pastram pasul mic
G = nx.Graph()
for nid, n in nodes.items():
    if n['kind'] != 'Gene':
        G.add_node(nid, **n)
for e in edges:
    if e['r'] in ('resembles', 'treats', 'palliates'):
        G.add_edge(e['s'], e['t'], r=e['r'])

def name(nid): return nodes[nid]['name']

def focal_graph(query):
    """Subgraf focal 2-hop: query -> compusi similari -> bolile lor. Muchiile treats/palliates ale query-ului sunt ascunse."""
    truth = {v for v in G[query] if G[query][v]['r'] == 'treats'}
    similar = [v for v in G[query] if G[query][v]['r'] == 'resembles']
    F = nx.Graph()
    F.add_node(query, **G.nodes[query])
    for c in similar:
        F.add_node(c, **G.nodes[c]); F.add_edge(query, c, r='resembles')
        for v in G[c]:
            if G[c][v]['r'] in ('treats', 'palliates'):
                F.add_node(v, **G.nodes[v]); F.add_edge(c, v, r=G[c][v]['r'])
    return F, truth, similar

def rank_candidates(F, query):
    ppr = nx.pagerank(F, personalization={query: 1.0}, alpha=0.85)
    cands = [n for n in F if F.nodes[n]['kind'] == 'Disease']
    rows = []
    for d in cands:
        support = sorted(name(c) for c in F[d] if F.nodes[c]['kind'] == 'Compound')
        rows.append((d, ppr[d], support))
    rows.sort(key=lambda x: (-round(x[1], 6), name(x[0])))   # tie-break determinist: scor, apoi nume
    return rows

if __name__ == '__main__':
    # alegem compusi "eligibili": au cel putin 1 'treats' si cel putin 3 compusi similari care trateaza ceva
    eligible = []
    for c in G:
        if G.nodes[c]['kind'] != 'Compound': continue
        F, truth, similar = focal_graph(c)
        n_dis = sum(1 for n in F if F.nodes[n]['kind'] == 'Disease')
        if truth and len(similar) >= 3 and n_dis >= 3:
            eligible.append((c, len(similar), n_dis, len(truth)))
    print(f'compusi eligibili: {len(eligible)} din {sum(1 for c in G if G.nodes[c]["kind"]=="Compound")}')

    random.seed(0)
    query = random.choice(eligible)[0] if len(sys.argv) < 2 else sys.argv[1]
    F, truth, similar = focal_graph(query)
    print(f'\nQUERY: {name(query)} ({query})')
    print(f'  compusi similari: {len(similar)}  | boli candidate: {sum(1 for n in F if F.nodes[n]["kind"]=="Disease")}')
    print(f'  ground truth (ascuns): {[name(t) for t in truth]}')
    print('\nRanking PageRank personalizat:')
    for i, (d, score, support) in enumerate(rank_candidates(F, query), 1):
        mark = '  <-- TRUTH' if d in truth else ''
        print(f'  {i:2d}. {name(d):40s} score={score:.4f}  support={len(support)} {support[:4]}{mark}')

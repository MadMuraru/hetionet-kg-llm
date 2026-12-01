"""Pasul 6: tabelul final pe cele 3 brate, cu interval Wilson 95% pentru acuratete.
    python 06_evaluate.py            # toate fisierele data/results_*.jsonl
Metrici per model si brat: Acc (pe toate ordinile), Acc canonic (ordinea 0), Majority-vote Acc, Flip rate, PSS,
Off-list (raspuns in afara listei de candidati), Off-list=truth (din acestea, cele care sunt adevarul ascuns),
No answer (text gol sau <think> neterminat). Un raspuns off-list ramane gresit in Acc.
Bratul graph_only = PageRank rank 1 (nu are nevoie de LLM).
Fisierele results_<model>_anon.jsonl (prompt-uri anonimizate, vezi 04 --anonymize) apar ca '<model> [anon]' si,
daca exista si rularea reala a aceluiasi model, in tabelele 'real vs anonimizat' cu diferenta in puncte procentuale."""
from pathlib import Path
BASE = Path(__file__).resolve().parent   # folderul in care se afla scriptul si datele
import json, glob, collections, math, re

def status_of(r):
    """(status, off_list_truth); pentru fisiere vechi, fara campul 'status', il deduce din 'raw'."""
    if 'status' in r: return r['status'], r.get('off_list_truth', False)
    if r['answer'] is not None: return 'ok', False
    text = re.sub(r'<think>.*?</think>', '', r.get('raw', ''), flags=re.S).strip()
    if not text or '<think>' in text: return 'empty', False
    return 'off_list', any(t.lower() in text.lower() for t in r['truth'])

def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (c - h, c + h)

cases = {c['case_id']: c for c in map(json.loads, open(BASE / 'cases.jsonl'))}
N = len(cases)
truth_present = sum(1 for c in cases.values() if any(x['disease'] in c['truth'] for x in c['candidates']))
chance = sum(sum(x['disease'] in c['truth'] for x in c['candidates']) / len(c['candidates']) for c in cases.values()) / N
print(f'cazuri: {N}   (adevarul e printre candidati in {truth_present}, deci acuratetea maxima posibila = {truth_present/N:.1%})')
print(f'ghicit aleator (un candidat la intamplare din lista): {chance:.1%}\n')

rank1 = {cid: c['candidates'][0]['disease'] for cid, c in cases.items()}       # rangul 1 PageRank
r1_ok = {cid: rank1[cid] in c['truth'] for cid, c in cases.items()}            # rangul 1 e corect?
anon_dis = json.load(open(BASE / 'anon_map.json'))['disease'] if (BASE / 'anon_map.json').exists() else {}
rank1_anon = {cid: anon_dis.get(d) for cid, d in rank1.items()}                # acelasi rang 1, cu codul DIS-NN

def pick(rs, r1):
    """(k, n): in cate apeluri raspunsul = rangul 1 PageRank. In graph_llm = rata de copiere;
    in llm_only (modelul nu vede rangurile) = acordul intamplator cu rangul 1, ca referinta."""
    return (sum(r['answer'] == r1[r['case_id']] for r in rs), len(rs))

def metrics(rs, anon):
    r1 = rank1_anon if anon else rank1
    by_case = collections.defaultdict(list)
    for r in rs: by_case[r['case_id']].append(r)
    st = [status_of(r) for r in rs]
    flips = 0; pss = 0; mv = 0
    for cid, grp in by_case.items():
        answers = [r['answer'] for r in grp]
        cnt = collections.Counter(answers); top, k = cnt.most_common(1)[0]
        flips += len(cnt) > 1; pss += k / len(grp)
        tied = sum(1 for v in cnt.values() if v == k) > 1
        mv += (not tied) and top is not None and top in grp[0]['truth']
    nc = len(by_case); canon = [r for r in rs if r['order'] == 0]
    return {'n': len(rs), 'k': sum(r['correct'] for r in rs), 'acc': sum(r['correct'] for r in rs) / len(rs),
            'canon': sum(r['correct'] for r in canon) / len(canon) if canon else None,
            'mv': mv / nc, 'flip': flips / nc, 'pss': pss / nc,
            'off': sum(s == 'off_list' for s, _ in st), 'off_t': sum(s == 'off_list' and t for s, t in st),
            'empty': sum(s == 'empty' for s, _ in st),
            'pick': pick(rs, r1), 'pick_ok': pick([r for r in rs if r1_ok[r['case_id']]], r1),
            'pick_bad': pick([r for r in rs if not r1_ok[r['case_id']]], r1),
            'pick_canon': pick(canon, r1), 'pick_shuf': pick([r for r in rs if r['order'] != 0], r1)}

M = {}   # (model, anon) -> {arm: metrici}
for path in sorted(glob.glob(str(BASE / 'results_*.jsonl'))):
    R = [json.loads(l) for l in open(path)]
    if not R: continue
    anon = Path(path).stem.endswith('_anon')
    M[(R[0]['model'], anon)] = {arm: metrics([r for r in R if r['arm'] == arm], anon)
                                for arm in ('llm_only', 'graph_llm') if any(r['arm'] == arm for r in R)}

pct = lambda x: '-' if x is None else f'{x:.1%}'
rate = lambda kn: '-' if not kn[1] else f'{kn[0]/kn[1]:.1%} (n={kn[1]})'
frac = lambda kn: kn[0] / kn[1] if kn[1] else None
delta = lambda a, b: '-' if a is None or b is None else f'{(b - a) * 100:+.1f} pp'

def table(hdr, rows):
    w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
    for r in [hdr] + rows: print('  '.join(str(x).ljust(w[i]) for i, x in enumerate(r)))

g1 = sum(r1_ok.values()); lo, hi = wilson(g1, N)
rows = [('graph_only (PageRank)', '-', f'{g1/N:.1%} [{lo:.0%}-{hi:.0%}]', '-', '-', '-', '-', '-', '-', '-')]
rows2 = []
for (model, anon), arms in M.items():
    label = model + (' [anon]' if anon else '')
    for arm, m in arms.items():
        lo, hi = wilson(m['k'], m['n'])
        rows.append((label, arm, f'{m["acc"]:.1%} [{lo:.0%}-{hi:.0%}]', pct(m['canon']), pct(m['mv']), pct(m['flip']),
                     f'{m["pss"]:.2f}', pct(m['off'] / m['n']), pct(m['off_t'] / m['n']), pct(m['empty'] / m['n'])))
        rows2.append((label, arm, rate(m['pick']), rate(m['pick_ok']), rate(m['pick_bad']), rate(m['pick_canon']),
                      rate(m['pick_shuf']), str(m['off']), str(m['off_t']), str(m['empty'])))

table(('Model', 'Arm', 'Acc [Wilson 95%]', 'Acc canonic', 'Majority-vote', 'Flip rate', 'PSS', 'Off-list', 'Off-list=truth', 'No answer'), rows)

if rows2:
    print('\nRaspuns = rangul 1 PageRank (graph_llm: rata de copiere; llm_only: acord intamplator, ca referinta).')
    print('Ultimele 3 coloane = numar de apeluri: in afara listei, din care = adevarul, fara raspuns.\n')
    table(('Model', 'Arm', 'Rank1 pick', 'cand rank1 corect', 'cand rank1 gresit', 'ordine canonica', 'ordine amestecata',
           'n off_list', 'n off_list_truth', 'n empty'), rows2)

# --- real vs anonimizat, pe acelasi model si brat ---
rows3 = []; rows4 = []
for (model, anon), arms in M.items():
    if anon or (model, True) not in M: continue
    for arm, r in arms.items():
        a = M[(model, True)].get(arm)
        if not a: continue
        rows3.append((model, arm, f'{r["n"]} / {a["n"]}', pct(r['acc']), pct(a['acc']), delta(r['acc'], a['acc']),
                      pct(r['canon']), pct(a['canon']), delta(r['canon'], a['canon']),
                      pct(r['mv']), pct(a['mv']), delta(r['mv'], a['mv'])))
        rp, apk = frac(r['pick']), frac(a['pick']); rb, ab = frac(r['pick_bad']), frac(a['pick_bad'])
        rows4.append((model, arm, pct(rp), pct(apk), delta(rp, apk), pct(rb), pct(ab), delta(rb, ab),
                      pct(r['flip']), pct(a['flip']), delta(r['flip'], a['flip']),
                      f'{r["off"]} / {a["off"]}', f'{r["empty"]} / {a["empty"]}'))
if rows3:
    print('\nReal vs anonimizat (compusi -> CMP-NNN, boli -> DIS-NN; aceleasi cazuri, ordini, ranguri si scoruri).')
    print('Delta = anonimizat - real, in puncte procentuale. Apeluri = real / anonimizat (daca difera de 525, rularea e partiala).\n')
    table(('Model', 'Arm', 'Apeluri', 'Acc real', 'Acc anon', 'Delta', 'Canonic real', 'Canonic anon', 'Delta',
           'MV real', 'MV anon', 'Delta'), rows3)
    print('\nReal vs anonimizat: alegerea rangului 1 PageRank, flip rate si raspunsuri neparsabile (numar de apeluri, real / anonimizat).\n')
    table(('Model', 'Arm', 'Rank1 real', 'Rank1 anon', 'Delta', 'R1 gresit real', 'R1 gresit anon', 'Delta',
           'Flip real', 'Flip anon', 'Delta', 'off_list r/a', 'empty r/a'), rows4)

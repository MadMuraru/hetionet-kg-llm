# Hetionet focal-subgraph benchmark for graph-assisted LLM drug repurposing

**Status: preliminary and unpublished. Please keep this repository private.**

Author: Madalina-Maria Muraru (UMFST G. E. Palade Targu Mures), supervisor Prof. Laszlo-Barna Iantovics.

## The task

For each of 175 drugs from Hetionet v1.0 we build a small focal subgraph: the drug, the drugs
structurally similar to it (`resembles`), and the diseases those similar drugs treat or palliate.
The drug's own `treats` edges are hidden and used as the correct answer. The candidate diseases
(about 9 per drug) are ranked with personalized PageRank from the query drug.

Three approaches pick one disease from the same candidate list:

| Arm | What it sees | Who decides |
|---|---|---|
| `graph_only` | the focal subgraph | PageRank, rank 1 (no model) |
| `llm_only` | drug name + candidate list | the language model |
| `graph_llm` | drug name + similar drugs + each candidate's rank, score and supporting drugs | the language model |

Each case is presented in three candidate orders (`order` 0 = sorted by score, 1 and 2 = shuffled
with seed 42), once with real names and once with every drug and disease name replaced by a code
(`CMP-NNN`, `DIS-NN`). That gives 175 x 2 arms x 3 orders = 1050 prompts per condition.

## Files

| File | Content |
|---|---|
| `01_slim_hetionet.py` | builds `hetionet_slim.json` from `hetionet-v1.0.json.bz2` (already built, you can skip it) |
| `02_focal_graph.py` | shows one focal subgraph and its ranking, e.g. `python 02_focal_graph.py Compound::DB00317` |
| `03_sweep_graph_only.py` | the graph-only arm on all cases |
| `04_make_prompts.py` | writes `cases.jsonl` and `prompts.jsonl`; with `--anonymize` writes `anon_map.json` and `prompts_anon.jsonl` |
| `05_run_ollama.py` | runs a prompt file through an Ollama model and writes `results_<model>[_<tag>].jsonl` |
| `06_evaluate.py` | reads every `results_*.jsonl` in the folder and prints the tables |
| `run_all.sh`, `run_bio.sh`, `run_anon.sh` | shell scripts written for the GPU pod. `run_all.sh` and `run_bio.sh` ran as they are. `run_anon.sh` was stopped after about 10 minutes; the runs with codes were then done one model at a time with the same `05_run_ollama.py` commands. The scripts also mention `deepseek-r1:8b`, whose runs did not finish and are not included |
| `hetionet_slim.json` | the part of Hetionet we use: Compound, Disease, Gene; `resembles`, `treats`, `palliates`, `binds` |
| `cases.jsonl` | 175 cases |
| `prompts.jsonl`, `prompts_anon.jsonl` | 1050 prompts each (real names, codes) |
| `anon_map.json` | name to code mapping, `{"compound": {...}, "disease": {...}}` |
| `results_*.jsonl` | complete runs (1050 calls each) for Llama-3-8B, Llama-3.2-3B, MedGemma-4B, BioMistral-7B with real names and codes, and Qwen3-4B with real names only |
| `evaluation_table.txt` | output of `06_evaluate.py` on these runs |
| `hardware.txt` | GPU, Ollama version and model ids of the runs, as logged on the pod. It also lists settings for `deepseek-r1:8b` and a folder `old_runs/`; these belong to unfinished runs that are not included |

Comments and console messages in the scripts are in Romanian.

### Fields

`cases.jsonl`: `case_id` (Hetionet id of the drug), `query` (drug name), `similar` (similar drugs),
`truth` (hidden diseases), `candidates` (list of `{rank, disease, score, support}`, sorted by rank).

`prompts*.jsonl`: `case_id`, `arm` (`llm_only` or `graph_llm`), `order` (0, 1, 2), `truth`,
`candidates` (disease names, always in rank order, not in the displayed order), `prompt` (the text
sent to the model; the displayed order is the order of the lines starting with `- `).

`results_*.jsonl`: `model`, `case_id`, `arm`, `order`, `truth`, `answer` (one of the candidates or
null), `correct`, `status` (`ok`, `off_list`, `empty`), `off_list_truth`, `text` (answer without the
thinking block), `raw` (first 2000 characters of the model output), `seconds`.

## How to run

```bash
pip install networkx scipy                    # networkx needs scipy for PageRank
python 03_sweep_graph_only.py                 # graph-only arm, should print Hit@1 = 50.3% for variant A
python 05_run_ollama.py llama3:latest         # real names  -> results_llama3_latest.jsonl
python 05_run_ollama.py llama3:latest --prompts prompts_anon.jsonl --tag anon   # codes
python 06_evaluate.py
```

Other options of `05_run_ollama.py`: `--limit N` (quick test), `--host`, `--num_predict`, `--num_ctx`.
An interrupted run continues from where it stopped.

## Settings used

- Decoding: temperature 0, seed 0, `num_predict` 64 (4096 for reasoning models).
- Ranking: PageRank score descending (rounded to 6 decimals), then disease name alphabetically.
  Ties are frequent, so this rule matters.
- Answer parsing: the thinking block is removed; the answer is the first candidate name that appears
  in the output. An answer that names no candidate is `off_list` and counts as wrong.
- All models compared in one table were run on the same GPU (see `hardware.txt`).

## Adding another model (API models, decision models)

`06_evaluate.py` only needs a file named `results_<name>.jsonl` (real names) or
`results_<name>_anon.jsonl` (codes) with one row per prompt and these fields:
`case_id`, `arm`, `order`, `truth`, `answer`, `correct`, `status`, and optionally `raw`.

- `answer` must be exactly one of the strings in the prompt row's `candidates`, or null.
- `correct` is true when `answer` is in `truth`.
- `status` is `ok`, `off_list` or `empty`.

For a decision model, the options of a call are the candidates of that prompt row, shown in the
order of the `- ` lines of the prompt. Please keep all three orders and both conditions, and keep
the raw output or the option scores, so the same evaluation can be applied.

## Known limitations

- The confidence intervals in the table are computed per call. The three orders of a case are not
  independent, so intervals per case (bootstrap over cases) are still to be done.
- The parsing of raw answers has not been audited by hand yet.
- In 19 of the 175 cases the hidden disease is not among the candidates, so the best possible
  accuracy is 89.1%.
- The correct answers are unbalanced (hypertension, asthma and hematologic cancer are frequent).
- Codes are assigned in alphabetical order of the names.
- The graph baseline is deliberately simple (PageRank on `resembles` only).

## Data source

Hetionet v1.0, Himmelstein et al., eLife 2017, https://github.com/hetio/hetionet (CC0).
`01_slim_hetionet.py` expects `hetionet-v1.0.json.bz2` (from `hetnet/json/` in that repository)
in this folder.

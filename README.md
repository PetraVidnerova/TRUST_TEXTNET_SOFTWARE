# Corpus Network  

This README file was generated on 2026-12-16 by Petra Vidnerová, petra@cs.cas.cz

Last updated: 2026-12-16.

Version: 1.0

----------------------
GENERAL INFORMATION
----------------------

- Software title: Corpus Network 

- Software DOI: TODO-DOI

- Authors:

|                 | ORCID                                 | Affiliation                                                  | 
| --------------- | ------------------------------------- | ------------------------------------------------------------ |
| Petra Vidnerová | https://orcid.org/0000-0003-3879-3459 | Institute of Computer Science, The Czech Academy of Sciences |
| Roman Neruda    | https://orcid.org/0000-0003-2364-5357 | Institute of Computer Science, The Czech Academy of Sciences |
| Jiří Šejnoha    | https://orcid.org/0000-0002-7504-7677 | Institute of Computer Science, The Czech Academy of Sciences |
| Jakub Mihálik   | https://orcid.org/0000-0002-1831-9023 | Institute of Philosophy, The Czech Academy of Sciences |
| Tomáš Marvan    | https://orcid.org/0000-0002-8487-5394 | Institute of Philosophy, The Czech Academy of Sciences |


- Main author's affiliation: Institute of Computer Science of the Czech Academy of Sciences
  - ROR: https://ror.org/0496n6574 

- Description:  Network text analysis for a collection of scholarly papers. Given a bibliographic export
(Zotero, Scopus, Web of Science, Dimensions — any table with a title, an abstract and a stable
key per paper) it builds a browsable similarity graph of the collection: papers are nodes,
edges link papers by the similarity of their abstracts, by shared keyphrases or by shared
references, and nodes are coloured by year, cluster or topic. The result is a set of static HTML
files that open from the filesystem with no server.


- Funding sources: This work has been funded by a grant from the Programme Johannes Amos Comenius under the Ministry of Education, Youth and Sports of the Czech Republic, CZ.02.01.01/00/23_025/0008711.

<center>
<img width="70%"  alt="image"  src="https://github.com/user-attachments/assets/9ca3112a-8e83-44db-8cd3-8e21d70c916c" />
</center>

- Language: English
  
- Key words: network text analysis, embeddings, scientific papers

- Field of study (FORD): 1.2 Computer and information sciences 

----------------------
REPOSITORY STRUCTURE
----------------------

| Path | What it holds |
|---|---|
| `src/corpus_network/` | The installable package: the pipeline stages, their tools and the shared modules they import; a stage runs as `uv run python3 -m corpus_network.<stage>` |
| `scripts/` | The comparison and threshold-sweep scripts, run as `uv run python3 scripts/<name>.py` |
| `index.html` | The hand-written landing page, copied beside each corpus's `graph.html` |
| `examples/` | The shipped example corpus: its export, its configuration and (gitignored) its `output/` |
| `data/` | Local corpora, one directory each with its configuration beside its artifacts; only files directly in a corpus directory named `*.toml` (configurations), `*.sh` (rerun scripts) or `*_annotations.py` (annotation adapters, which import the `corpus_network` package) are tracked |
| `tests/` | The test suites |
| `docs/` | Reference documentation, including [`corpus.example.toml`](docs/corpus.example.toml), the full configuration schema |


----------------------
LEGAL AND ETHICAL ASPECTS
----------------------

- License: MIT
  
- Conditions of use: https://opensource.org/license/mit

- Copyrights/restrictions: none

- Ethical aspects: none

  

----------------------
CITATION OF THIS SOFTWARE
----------------------

Vidnerová, et al. (2026). Corpus Network. Zenodo. TODO-DOI 



<hr> <hr>

# About Corpus Network

Network text analysis for a collection of scholarly papers. Point it at a bibliographic export
(Zotero, Scopus, Web of Science, Dimensions — any table with a title, an abstract and a stable
key per paper) and it builds a browsable similarity graph of the collection: papers are nodes,
edges link papers by the similarity of their abstracts, by shared keyphrases or by shared
references, and nodes are coloured by year, cluster or topic. The result is a set of static HTML
files that open from the filesystem with no server.

What it combines:

- **Three aligned representation spaces** — *semantic* (SPECTER2 embeddings), *lexical* (TF-IDF),
  and *fine-tuned* (a SPECTER2 LoRA adapter trained on the corpus's own bibliographic coupling).
  Every analysis can run against any of them.
- **Clustering and topic modelling per space** — UMAP + HDBSCAN, Louvain communities, BERTopic —
  with a provenance record saying which space, method and parameters produced each column.
- **Comparative evaluation** of the graphs the spaces produce, scored each in its own space.
- **An interactive viewer** that works at ten thousand papers, per-paper detail pages, a
  keyphrase co-occurrence graph and a Gephi export.
- **An optional annotation plugin**: classify papers against your own claim set, or load
  classifications produced elsewhere.

Everything is driven by one configuration file per corpus; no Python needs editing.

> **Licence: not yet decided.** The repository carries no licence, and publication waits on that
> decision. Until then, no rights to use, copy or redistribute the code are granted.

---


## Install

Requires Python ≥ 3.14 and [uv](https://github.com/astral-sh/uv).

```bash
git clone <this repository>
cd <its directory>
uv sync
```

`uv sync` installs every dependency, CPU and GPU stages alike, and the project itself as the
`corpus_network` package, so the stages import each other from any working directory. Every stage runs on CPU; only
fine-tuning wants a GPU.

---

## Quickstart: the example corpus

`examples/arxiv-bibliometrics/` holds 200 real arXiv papers on citation analysis (arXiv's
Digital Libraries category; arXiv's metadata is CC0) as a Zotero-shaped CSV export, plus the
`corpus.toml` that describes it. Run from the repository root — no network, no credentials, no
GPU, no model download:

```bash
export HF_HUB_OFFLINE=1
uv run python3 -m corpus_network.csv2csv --config examples/arxiv-bibliometrics/corpus.toml
uv run python3 -m corpus_network.embed_tfidf --config examples/arxiv-bibliometrics/corpus.toml
uv run python3 -m corpus_network.cluster_papers --config examples/arxiv-bibliometrics/corpus.toml
uv run python3 -m corpus_network.topic_model --tfidf --config examples/arxiv-bibliometrics/corpus.toml
uv run python3 -m corpus_network.export_html --config examples/arxiv-bibliometrics/corpus.toml
uv run python3 -m corpus_network.export_paper_pages --config examples/arxiv-bibliometrics/corpus.toml
cp index.html examples/arxiv-bibliometrics/output/
```

The last step copies the landing page beside the graph; each paper page's "Back to graph" link
points at it. Then open it in a browser:

```bash
xdg-open examples/arxiv-bibliometrics/output/index.html     # macOS: open …
```

`HF_HUB_OFFLINE=1` stays set in that shell. Before running a stage that downloads a model
(`embed_specter2.py`, `extract_keywords.py`, `classify_theses.py`) for the first time,
`unset HF_HUB_OFFLINE` — with it set, those stages refuse instead of downloading.

Everything is written under `examples/arxiv-bibliometrics/output/` (gitignored): the canonical
table `Bibliometrics.csv`, the lexical array and its index, the clusters table with its
provenance record, the topic labels, `graph.html` and one page per paper in `papers/`.

Along the way each stage says what it skipped and why — the semantic space is disabled in this
example, there are no keyphrases and no coupling matrix — and the graph offers only what was
built. `tests/test_example_corpus.py` reads these commands from this README and runs them.

`fetch_arxiv.py` beside the example is the one-off helper that produced `export.csv` from arXiv's
OAI-PMH interface on 2026-09-28; its docstring records the arguments. It is not part of the
quickstart. OAI-PMH selects by each record's last-modified date, which moves when a paper is
revised, so a rerun may select different papers.

---

## Your own corpus

### 1. Export your bibliography

Any tabular export works as long as it has one column that identifies each paper uniquely and
stably (Zotero's `Key`, a Scopus EID, a DOI column if every row has one). That column becomes the
`paper_id` every derived table, every paper page and every external annotation is keyed by.
Ingest refuses a row with no identifier and two rows sharing one, naming the source lines.

### 2. Write a `corpus.toml`

The minimal configuration names the export and maps its columns onto the canonical fields:

```toml
[corpus]
name = "MyField"          # prefixes every derived file: MyField.csv, MyField_clusters.csv, …
output_dir = "output"     # relative to this file; give each corpus its own

[source]
path = "my_export.csv"    # relative to this file

[source.fields]           # every field must be mapped; the mapping replaces the default
key      = "Key"
authors  = "Author"
year     = "Publication Year"
title    = "Title"
journal  = "Publication Title"
volume   = "Volume"
issue    = "Issue"
pages    = "Pages"
doi      = "DOI"
url      = "Url"
abstract = "Abstract Note"
```

Only `key` must exist in the export; any other mapped column that is missing is warned about
and left blank.

**The full schema is documented in [`docs/corpus.example.toml`](docs/corpus.example.toml)**, every key with
its default and its meaning. The sections that matter most:

| Section | What it controls |
|---|---|
| `[corpus]` | `name` (and optional `slug` / `prefix`) namespaces the artifacts; `output_dir` keeps two corpora in one working tree from colliding |
| `[source]`, `[source.fields]` | The export and its column mapping |
| `[artifacts]` | Override any single artifact's filename |
| `[openalex]` | `contact` (required by the network stages, no default), `api_key_file` / `api_key_env` (optional; the key is never written in the config) |
| `[spaces.semantic]`, `[spaces.lexical]`, `[spaces.finetuned]` | `enabled`, models, thresholds, viewer steps, and the graph `strategy` (`threshold` or `knn` with `knn_k`) — **per space**, because lexical cosines sit ~1.5 orders of magnitude below semantic ones (~0.02 vs ~0.91 median) |
| `[clustering]`, `[topics]` | UMAP / HDBSCAN / Louvain parameters |
| `[keyphrases]` | Keyphrase model and cut-off |
| `[viewer]` | Year-colour range, keyword/coupling steps, and the scale gates for large corpora |
| `[annotation]` | The optional annotation plugin (off by default) |

**Size the clustering to your corpus.** The defaults (HDBSCAN minimum cluster size 30, 15 UMAP
components) suit corpora of several hundred papers and more; on a small corpus they leave most
papers as noise. `examples/arxiv-bibliometrics/corpus.toml` shows the overrides for N = 200.

### 3. Find the configuration

Every script takes `--config PATH`. Without it a script looks for the `CORPUS_CONFIG`
environment variable, then for `corpus.toml` in the working directory; with none of these it
refuses to run — there is no built-in corpus. To see what a run would use:

```bash
uv run python3 -m corpus_network.corpus_config --config my/corpus.toml
```

`export_html.py` also records the resolved configuration as `corpus.resolved.json` in the output
directory, so a graph can be traced back to the parameters that produced it.

### 4. Run the stages

The quickstart's six commands are the core path. Add the optional stages below as your
situation allows, in the order of the catalogue.

---

## Stage catalogue

Each stage is a standalone script: it reads files, writes files, and can be re-run on its own
as long as its inputs exist. Nothing is held in memory between stages, and an expensive stage
never has to be re-run because a later one failed. Filenames below use the default templates,
with `{prefix}` the corpus name; all of them land in `[corpus].output_dir`.

### Core path — CPU, offline

| Stage | Reads | Writes |
|---|---|---|
| `csv2csv.py` — ingest | the source export (or `{source}_abstracts.csv` when `fetch_abstracts.py` has run) | `{prefix}.csv`: `paper_id, authors, year, title, journal, volume, issue, pages, doi, url, abstract` |
| `embed_tfidf.py` — lexical space | `{prefix}.csv` | `{prefix}_lexical_embeddings.npy`, `{prefix}_lexical_index.csv`, a build record |
| `cluster_papers.py` — clustering | a space's array, the index | `{prefix}_clusters.csv` (one `cluster_*` column per method), `{prefix}_clusters.record.json` |
| `topic_model.py` — BERTopic | a space's array, the abstracts | `{prefix}_topic_labels_{space}.json`, a `cluster_topic*` column |
| `export_html.py` — the viewer | everything above that exists | `graph.html`, `corpus.resolved.json` |
| `export_paper_pages.py` — detail pages | the corpus and clusters tables | `papers/{paper_id}.html` |

`cluster_papers.py` with no `--method` runs every method it can and skips the rest, printing the
reason (`--method NAME` asks for one and refuses if it cannot run):

| Method | Space | Algorithm |
|---|---|---|
| `embeddings`, `embeddings_ft`, `tfidf` | semantic, fine-tuned, lexical | UMAP → HDBSCAN |
| `louvain_embeddings`, `louvain_embeddings_ft`, `louvain_tfidf` | semantic, fine-tuned, lexical | Louvain on the similarity graph |
| `keywords`, `louvain_keywords` | keyphrases | UMAP → HDBSCAN / Louvain on shared keyphrases |
| `stance` | annotation | HDBSCAN on stance vectors (annotation on only) |

`topic_model.py` fits the semantic space by default; `--ft` and `--tfidf` pick the others.

### Semantic space — CPU (GPU helps), one model download

| Stage | Writes |
|---|---|
| `embed_specter2.py` | `{prefix}_semantic_embeddings.npy`, `{prefix}_semantic_index.csv`, a build record |
| `extract_keywords.py` | `{prefix}_keywords.csv` (keyphrases for keyword edges, keyword clustering and the keyword graph) |

Both download a model from Hugging Face on first use and work offline once it is cached. With
`HF_HUB_OFFLINE=1` and no cached model they refuse, naming the model — they never fall back to
something else. `embed_specter2.py --index-only` rebuilds the index alone, with no model.

### Network stages — need `[openalex].contact`

| Stage | Writes |
|---|---|
| `fetch_abstracts.py` | `{source}_abstracts.csv`: the export with missing abstracts backfilled from OpenAlex |
| `find_openalex_ids.py` | `{prefix}_openalex.csv`: every row with its OpenAlex id and `match_method` (`doi`, …, `unmatched`, `failed`) |
| `fetch_references.py` | `{prefix}_references.csv`: reference lists per OpenAlex id, with `status` `ok` / `not_found` / `failed` |
| `compute_coupling.py` | `{prefix}_coupling.npz` / `.csv` (no network itself): shared-reference counts for every pair |

They refuse, before sending any request, until `[openalex].contact` is set. The API key is
optional (`[openalex].api_key_file`, default `openalex_api_key.txt`, or the `OPENALEX_API_KEY`
variable) and never belongs in the configuration. The fetchers checkpoint every 25 requests and
resume where they stopped; outcomes are recorded, never dropped.

### Fine-tuned space — GPU

| Stage | Writes |
|---|---|
| `finetune_specter2.py` | a LoRA adapter in `[artifacts].adapter_out_dir` (default `{prefix}_adapter_new/`) with `training.json` |
| `embed_specter2.py --finetuned` | `{prefix}_finetuned_embeddings.npy`, reading `[artifacts].adapter_dir` (default `{prefix}_adapter/`) |

Fine-tuning uses the coupling matrix as its training signal; hyperparameters come from
`[spaces.finetuned]` (or flags such as `--epochs`, `--lr`, `--min-coupling`). Training writes one
directory and embedding reads another, so a run never overwrites the adapter in use: to adopt a
new adapter, point `adapter_dir` at it. Then re-run the analysis stages with `--method
embeddings_ft` / `louvain_embeddings_ft` and `topic_model.py --ft`.

### Other exports

| Stage | Writes |
|---|---|
| `export_keyword_graph.py` | `keyword_graph.html`: keyphrase co-occurrence graph with a year slider (needs `extract_keywords.py`) |
| `export_gephi.py --space NAME` | `{prefix}_graph.gexf` / `{prefix}_graph_ft.gexf` / `{prefix}_graph_tfidf.gexf` for [Gephi](https://gephi.org/) |
| `export_timeline.py` | `timeline.html`: stances per year (annotation on only) |
| `graph_layout.py` | `{prefix}_layout*.csv`: precomputed node positions (the viewer calls it itself above `[viewer].layout_min_nodes`) |

`index.html` is a corpus-neutral landing page that embeds `graph.html` and links
`keyword_graph.html`; copy it into the output directory beside them (the paper pages link back
to it there).

### Integrity tools

| Script | Does |
|---|---|
| `verify_alignment.py` | Proves every enabled array and the coupling matrix against the canonical corpus through their build records; exit 2 on any divergence |
| `rebuild_spaces.py` | Rebuilds every enabled space and the coupling matrix, then runs the guard |
| `migrate_identity.py` | Attaches `paper_id` to tables produced before identifiers existed, touching no array (`--check` reports only) |

---

## How it holds together

- **Identity is a `paper_id`, not a row number.** Every join goes through it. Arrays are still
  addressed by row, so each array writer leaves a build record listing the `paper_id` sequence it
  was built from, and every consumer proves the array against the table it is about to join with
  before using it. A diverged or unrecorded array is refused, never silently used.
- **Order-sensitive analyses run in canonical `paper_id` order** (UMAP's neighbour graph and
  Louvain's tie-breaking depend on input order) and results are permuted back, so re-ingesting
  a shuffled export gives the same clusters.
- **The core path degrades, it does not crash.** A disabled or unbuilt space, missing keyphrases,
  a missing coupling matrix or annotation turned off each drop what depends on them, with the
  reason printed and — in the viewer — shown on the page. A stage that is asked explicitly for
  something it cannot do refuses with a non-zero exit and says what to run first.
- **Similarity graphs never need a dense N × N matrix.** `graph_construction.py` builds edges a
  row block at a time, either every pair above a threshold or each paper's `knn_k` nearest
  neighbours (the strategy that bounds the edge count on a large corpus).
- **The viewer is one self-contained file at any size.** Above `[viewer].layout_min_nodes` papers
  the layout is precomputed; `max_display_edges` and `max_embedded_edges` bound what is drawn and
  shipped.

---

## Annotation (optional)

Off by default. With it off no annotation file is opened and the viewer and paper pages carry no
annotation control. To turn it on, declare your own claims — there is no built-in claim set:

```toml
[annotation]
enabled = true

[[annotation.claims]]
key   = "open_access_helps"
topic = "whether open access increases citations"
pro   = "Open access increases citations."
con   = "Open access does not increase citations."
label = "Open access helps?"

[[annotation.sources]]          # optional: classifications produced elsewhere
name  = "reviewer"
label = "Second reader"
path  = "reviewer_stances.jsonl"
```

`classify_theses.py` classifies every paper against each claim with a zero-shot NLI model
(CPU works, slowly) and becomes the `nli` source. External sources are JSONL, one record per
paper and claim, joined on `paper_id`:

```json
{"paper_id": "2303.08090", "claim": "open_access_helps", "stance": "supports", "reason": "…"}
```

`stance` is `supports`, `opposes` or `neutral`; `reason` is optional. Records naming an unknown
paper or claim are counted and skipped; malformed lines are reported by number. Files in any
other shape need a small corpus-local adapter that converts them to this schema. Annotated
corpora also get `cluster_papers.py --method stance` and `export_timeline.py`.

---

## Comparing the spaces

A separate family of scripts, not part of the pipeline, compares the graphs the spaces produce
on structural and cluster-quality measures and writes `.csv` / `.txt` / `.tex` / `.png` files for
a write-up. Every input is proven against the index first; each space is cut at its own
`[spaces.<name>].threshold`; silhouette and Davies–Bouldin are scored in each graph's own cosine
space (the coupling graph, which has none, in the semantic space) and every output names the
space it was scored in.

| Script | Compares |
|---|---|
| `compare_three_graphs.py` | Coupling, lexical, semantic and fine-tuned graphs side by side (a disabled or unbuilt space drops its column, with the reason stated) |
| `compare_fixed_density.py` | The same at matched edge density rather than matched threshold |
| `compare_knn.py` | k-nearest-neighbour graphs instead of threshold graphs |
| `threshold_sweep.py` | Graph statistics over a sweep of thresholds |
| `compare_graphs.py`, `compare_communities.py`, `compare_nodes.py` | Two spaces, `--spaces A B` (default `semantic finetuned`): graph, community and node-level comparison |
| `plot_density_vs_threshold.py`, `plot_lcc_vs_threshold.py`, `plot_modularity_silhouette_vs_threshold.py`, `plot_path_length_vs_threshold.py` | Threshold-sweep figures for two spaces, each over its own range (`--min/--max`, `--tfidf-min/--tfidf-max`) |

Shared flags: `--config`, `--resolution` / `--seed` for Louvain, `--csv` / `--txt` / `--tex` /
`--png` for output paths (default under the output directory).

---

## ARTCON, the reference corpus

The framework grew out of ARTCON, a bibliography of ~700 papers on artificial consciousness, and
ARTCON still runs on it as one configured corpus among others. It is the framework's regression
reference: its configuration reproduces the original analyses. Its corpus directory is
`data/artcon/`, laid out like the example corpus: the configuration sits beside every artifact
it resolves (paths resolve against the configuration file's directory). Its data is not in the
repository — `data/` is gitignored except its configurations, the rerun script and the LLM
classifications the annotation layer is built from (the papers' export and every derived artifact
are not). The tracked files are:

| File | Role |
|---|---|
| `data/artcon/artcon.toml` | ARTCON's configuration: its Zotero export and field mapping, the artifact filenames its data has always had (pinned under `[artifacts]`), its year range, and its annotation layer — five claims and three external classification sources |
| `data/artcon/artcon_annotations.py` | The corpus-local adapter that converts ARTCON's three LLM classification files (below) into the documented annotation schema; it sits beside the configuration it defaults to |
| `data/artcon/claude_classifications.json` | The Claude (Opus) run's classifications: one record per paper and claim (`paper_key`, `thesis_id`, `classification`, `reason`) — the `claude` source |
| `data/artcon/gemini_classifications.json` | The Gemini run's classifications, in the same shape — the `gemini` source |
| `data/artcon/claude_results.jsonl` | The Fable run's classifications, one line per paper with every claim's `output` and `justification` — the `fable` source, despite its name (the adapter reads it when no `fable_results.jsonl` is present) |
| `data/artcon/regenerate_artcon.sh` | ARTCON's tail-end rerun after a new adapter: re-cluster, rebuild the lexical space, re-topic, regenerate the pages, the graph and the comparison; it runs from the repository root whatever the working directory |

ARTCON runs only with its configuration named explicitly, from the repository root:

```bash
uv run python3 data/artcon/artcon_annotations.py            # once: LLM files → JSONL sources
uv run python3 -m corpus_network.export_html --config data/artcon/artcon.toml
uv run python3 -m corpus_network.export_paper_pages --config data/artcon/artcon.toml
cp index.html data/artcon/                                  # the landing page, beside graph.html
data/artcon/regenerate_artcon.sh                            # after finetune_specter2.py
```

---

## Tests

```bash
uv run python3 -m pytest
```

The suites live in `tests/` (pytest finds them there; they import the installed `corpus_network` package and the
comparison scripts from `scripts/`, which `pyproject.toml` puts on pytest's path). pytest is a dev-group dependency (`uv sync`
installs it). The suites run on synthetic corpora and the example corpus: no network, no GPU and
no model download. A few tests read ARTCON's data artifacts under `data/artcon/` when they are
present and skip otherwise. `tests/test_example_corpus.py` runs the
quickstart and scans the tracked files for home paths, e-mail addresses, credentials and
reference-corpus literals outside the files declared for it.

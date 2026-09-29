"""
Corpus configuration resolver.

Every pipeline script asks this module where its inputs and outputs live, which
source columns carry the canonical fields, who to identify as when calling
OpenAlex, and where credentials are kept.  Nothing corpus-specific is declared
in the pipeline scripts themselves any more.

Discovery
---------
The configuration is a TOML file, read with the standard library's ``tomllib``
(no new dependency).  It is located by, in order:

1. an explicit path passed to :func:`load_config`;
2. ``--config PATH`` (or ``--config=PATH``) on the command line;
3. the ``CORPUS_CONFIG`` environment variable;
4. ``corpus.toml`` in the current working directory.

If none of those turns one up, nothing runs: :func:`load_config` raises a
:class:`ConfigError` naming all three.  There is no fallback corpus — a run
with no configuration must not silently become some particular corpus.  The
built-in defaults below are corpus-neutral method settings (models,
thresholds, clustering knobs) and prefix-namespaced artifact names; a corpus
file supplies what the corpus *is*: its source, its field mapping and, if it
wants them, its own artifact names and year range.

Paths
-----
* The *source* bibliography and any externally supplied annotation files are
  resolved relative to the configuration file's directory.
* Every *derived* artifact is resolved relative to ``[corpus].output_dir``,
  which itself defaults to ``.``.  A second corpus declares its own output
  directory and therefore cannot overwrite the first one's artifacts.

Usage in a script::

    from corpus_network import corpus_config

    CFG    = corpus_config.load_or_exit()
    INPUT  = CFG.artifact("openalex")
    OUTPUT = CFG.artifact("keywords")

and, in ``main()``::

    parser = argparse.ArgumentParser()
    corpus_config.add_config_argument(parser)
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

__all__ = [
    "ConfigError",
    "CorpusConfig",
    "add_config_argument",
    "check_non_negative_int",
    "check_number",
    "check_positive_int",
    "check_strategy",
    "load_config",
    "load_or_exit",
    "year_range",
]

CONFIG_FILENAME = "corpus.toml"
CONFIG_ENV_VAR = "CORPUS_CONFIG"
# The name a corpus gets when its configuration does not give one.  Neutral on
# purpose: it prefixes every derived artifact, so it must not be any real
# corpus's name.
DEFAULT_CORPUS_NAME = "corpus"


class ConfigError(Exception):
    """Raised when the configuration is absent-but-required, unreadable or invalid."""


# ── Defaults ─────────────────────────────────────────────────────────────────
#
# Corpus-neutral: method settings and the shape of a corpus definition.  What a
# corpus *is* — its name, its source export, the columns that export uses, its
# year range — comes from its configuration file and from nowhere else.

DEFAULTS: dict = {
    "corpus": {
        "name": DEFAULT_CORPUS_NAME,
        # slug / prefix default to values derived from `name`
        "slug": None,
        "prefix": None,
        "output_dir": ".",
    },
    "source": {
        # Which ingest flavour the export came from.  Informational for now;
        # what actually drives ingest is the field mapping below.
        "kind": None,
        # Required: the export to ingest, relative to the configuration file.
        "path": None,
        # Canonical field  →  column name in the source export.  Required, and
        # every canonical field must be mapped; there is no default export.
        "fields": {},
    },
    # Explicit per-artifact filename overrides; keys are those of
    # ARTIFACT_TEMPLATES below.  Empty by default — the templates apply.
    "artifacts": {},
    "openalex": {
        # No default: publishing one person's address as every user's API
        # identity is exactly what this module exists to prevent.
        "contact": None,
        "api_key_file": "openalex_api_key.txt",
        "api_key_env": "OPENALEX_API_KEY",
        "request_delay": 0.1,
        "max_retries": 6,
    },
    # Representation spaces.  Each is switched on or off by its own `enabled`
    # key; all three are on by default.  A configuration that
    # enables none is refused at load — there would be nothing to build a graph
    # from.  The coupling matrix is not a space and is not selectable here.
    "spaces": {
        "semantic": {
            "enabled": True,
            "base_model": "allenai/specter2_base",
            "adapter": "allenai/specter2",
            "batch_size": 16,
            "max_length": 512,
            "threshold": 0.94,
            "viewer_min": 0.92,
            "viewer_default": 0.93,
            "viewer_steps": [0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98],
            # How this space's similarity graph is built.  "threshold" keeps
            # every pair at or above `threshold`; "knn" keeps each row's
            # `knn_k` nearest neighbours instead, which is what bounds the edge
            # count on a large corpus.  `block` is rows per pass: the
            # similarity scratch is min(block, N) x N floats instead of the
            # dense N x N — so a corpus smaller than `block` is still one
            # block.  kNN costs more on top of that (an int64 index array twice
            # the block's size, plus the whole edge accumulator); see
            # graph_construction.py.
            "strategy": "threshold",
            "knn_k": 15,
            "block": 1024,
        },
        "lexical": {
            "enabled": True,
            "max_features": 20000,
            "ngram_max": 2,
            "min_df": 2,
            # TF-IDF cosines sit ~1.5 orders of magnitude below SPECTER2's
            # (~0.02 median vs ~0.91), so the lexical space carries its own
            # thresholds throughout.
            "threshold": 0.10,
            "viewer_min": 0.08,
            "viewer_default": 0.12,
            "viewer_steps": [0.08, 0.10, 0.12, 0.15, 0.20],
            "strategy": "threshold",
            "knn_k": 15,
            "block": 1024,
        },
        "finetuned": {
            "enabled": True,
            "threshold": 0.94,
            "viewer_min": 0.92,
            "viewer_default": 0.93,
            "viewer_steps": [0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98],
            "strategy": "threshold",
            "knn_k": 15,
            "block": 1024,
            # Coupling-supervised LoRA fine-tuning hyperparameters.
            "epochs": 3,
            "learning_rate": 2e-5,
            "batch_size": 16,
            "max_length": 512,
            "lora_rank": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.1,
            "min_coupling": 2,
            "pool": "cls",
            "seed": 42,
        },
    },
    "keyphrases": {
        "model": "ml6team/keyphrase-extraction-kbir-inspec",
        "batch_size": 16,
        "min_score": 0.5,
    },
    "clustering": {
        "umap_n_components": 15,
        "umap_min_dist": 0.0,
        "umap_n_neighbors_embeddings": 8,
        "umap_n_neighbors_lexical": 15,
        "umap_n_neighbors_keywords": 15,
        "hdbscan_min_cluster_size": 30,
        "hdbscan_min_samples": 2,
        "hdbscan_stance_min_cluster_size": 15,
        "louvain_min_shared_keywords": 2,
        "louvain_seed": 42,
        "random_state": 42,
    },
    "topics": {
        "umap_n_components": 15,
        "umap_n_neighbors": 8,
        "umap_min_dist": 0.0,
        "hdbscan_min_cluster_size": 15,
        "hdbscan_min_samples": 2,
        "ngram_max": 2,
        "min_df": 2,
        "nr_topics": "auto",
        "random_state": 42,
    },
    "viewer": {
        # The year-colour range.  Unset, it is the corpus's own: the min / max
        # of the `year` column at export, blanks ignored (see year_range()).
        "year_min": None,
        "year_max": None,
        "min_shared_keywords": 2,
        "min_shared_refs": 3,
        "keyword_steps": [1, 2, 3],
        "coupling_steps": [2, 3, 5, 10],
        # Scale gates for the exported viewer.  Every default here is above
        # what a corpus of a few hundred papers needs, so a small corpus is
        # exported whole; they only bite a corpus the browser could not
        # otherwise open.
        #
        # At or above this many papers the layout is precomputed (see
        # graph_layout.py) and the page starts frozen instead of asking vis.js
        # to force-lay-out the corpus on load.
        "layout_min_nodes": 2000,
        # Most edges drawn at once.  The reader can lower it in the page; the
        # strongest edges up to the limit are the ones drawn, and the count
        # says "X of Y".
        "max_display_edges": 100000,
        # Most edges embedded in the file for one space.  A threshold pool at
        # ten thousand papers is ~20M edges; the export refuses that space and
        # names [spaces.<name>].strategy = "knn" rather than writing a file no
        # browser will open.
        "max_embedded_edges": 1000000,
        # The keyword-overlap pool is built by a pairwise loop and the coupling
        # pool is unbounded; above this many papers both modes are omitted with
        # the reason printed and shown in the page.
        "quadratic_max_nodes": 2000,
        # UMAP knobs for the precomputed layout (export_gephi.py's recipe).
        "layout_n_neighbors": 15,
        "layout_min_dist": 0.1,
        "layout_random_state": 42,
        # Side of the box the layout is fitted into, in vis.js coordinates.
        "layout_scale": 2000.0,
        # Keyword co-occurrence graph (export_keyword_graph.py): a keyphrase
        # is a node when it appears in at least `keyword_graph_min_docs`
        # documents, and a pair is an edge when it co-occurs in at least
        # `keyword_graph_min_cooccurrence` of them.
        "keyword_graph_min_docs": 3,
        "keyword_graph_min_cooccurrence": 2,
    },
    # The annotation plugin (see annotation.py).  Off unless a corpus switches
    # it on, and a corpus that does must bring its own claim set: there is no
    # default claim, so a bare run exercises no annotation code path at all.
    "annotation": {
        "enabled": False,
        # [[annotation.claims]]: key, topic, pro, con and an optional label.
        "claims": [],
        # Zero-shot NLI classifier classify_theses.py runs against the claims.
        # Its output table is the "annotations" artifact, read back as a source.
        "nli_model": "cross-encoder/nli-deberta-v3-large",
        "nli_label": "NLI",
        # [[annotation.sources]]: name, label, path (documented-schema JSONL).
        "sources": [],
    },
}

# Derived-artifact filenames.  ``{prefix}`` is ``[corpus].prefix`` (defaulting
# to ``[corpus].name``), and the per-space artifacts are named after the space
# they belong to.  A corpus that keeps older filenames pins them in its own
# ``[artifacts]`` table.
ARTIFACT_TEMPLATES: dict[str, str] = {
    # Corpus tables
    "source_with_abstracts": "",       # derived from the source filename
    "canonical": "{prefix}.csv",
    "openalex": "{prefix}_openalex.csv",
    "keywords": "{prefix}_keywords.csv",
    "clusters": "{prefix}_clusters.csv",
    "references": "{prefix}_references.csv",
    "coupling_npz": "{prefix}_coupling.npz",
    "coupling_csv": "{prefix}_coupling.csv",
    "annotations": "{prefix}_theses.csv",
    # Representation spaces (one row order, shared by all of them)
    "semantic_embeddings": "{prefix}_semantic_embeddings.npy",
    "finetuned_embeddings": "{prefix}_finetuned_embeddings.npy",
    "lexical_embeddings": "{prefix}_lexical_embeddings.npy",
    "index": "{prefix}_semantic_index.csv",
    "lexical_index": "{prefix}_lexical_index.csv",
    # Build records: the paper_id sequence each array was built from, written
    # in the same run as the array.  verify_alignment.py proves every enabled
    # array, and the coupling matrix, against the canonical corpus with them.
    "semantic_record": "{prefix}_semantic_embeddings.record.json",
    "finetuned_record": "{prefix}_finetuned_embeddings.record.json",
    "lexical_record": "{prefix}_lexical_embeddings.record.json",
    "coupling_record": "{prefix}_coupling.record.json",
    # Provenance of the clusters table: for each cluster_* column, the space,
    # method and parameters that produced it and a digest of its input
    # (analysis_record.py).  Rewritten after every write of the table.
    "clusters_record": "{prefix}_clusters.record.json",
    # Topic labels, per space
    "topic_labels": "{prefix}_topic_labels_semantic.json",
    "topic_labels_ft": "{prefix}_topic_labels_finetuned.json",
    "topic_labels_lexical": "{prefix}_topic_labels_lexical.json",
    # Pre-computed 2-D node positions, per space: `paper_id,x,y`, keyed by
    # identifier so a re-ingest cannot move one paper's position onto another.
    "layout_semantic": "{prefix}_layout.csv",
    "layout_finetuned": "{prefix}_layout_ft.csv",
    "layout_lexical": "{prefix}_layout_tfidf.csv",
    # The LoRA adapter directory `embed_specter2.py --finetuned` reads.
    "adapter_dir": "{prefix}_adapter",
    # Where finetune_specter2.py writes a freshly trained adapter.  Deliberately
    # NOT the same key: a training run must never overwrite the adapter the
    # embedding step is currently reading.  Point `adapter_dir` at it once a run
    # has produced something worth embedding with.
    "adapter_out_dir": "{prefix}_adapter_new",
    # Exports
    "graph_html": "graph.html",
    "paper_pages_dir": "papers",
    "viewer_entry": "index.html",
    "resolved_config": "corpus.resolved.json",
    # Per-year stance charts from one annotation source (export_timeline.py).
    "timeline_html": "timeline.html",
    # Graph-exchange file for Gephi, per space (export_gephi.py): the layout
    # artifacts' suffix pattern, nodes keyed by paper_id.
    "gexf_semantic": "{prefix}_graph.gexf",
    "gexf_finetuned": "{prefix}_graph_ft.gexf",
    "gexf_lexical": "{prefix}_graph_tfidf.gexf",
    # Keyphrase co-occurrence graph with a year slider (export_keyword_graph.py).
    "keyword_graph_html": "keyword_graph.html",
}

# The canonical column carrying a paper's stable identifier.  It is assigned at
# ingest from the source column named by ``[source.fields].key`` and travels with
# the paper through every derived table, so joins are by identity and never by
# row position.  Row order is still how the numpy arrays are addressed — but it
# is an implementation detail of those arrays, not the definition of a paper.
PAPER_ID_FIELD = "paper_id"

# Canonical field → the ``[source.fields]`` entry that supplies it, where the two
# names differ.  ``paper_id`` is declared as ``key`` because that is what it is in
# the export: the reference manager's own record key.
SOURCE_FIELD_ALIASES = {PAPER_ID_FIELD: "key"}

# The representation spaces, in the order rebuild_spaces.py builds them: the
# fine-tuned space after the semantic one it derives from, the lexical one last.
SPACE_NAMES = ("semantic", "finetuned", "lexical")

# Graph-construction strategies a space may select.  The names and the defaults
# live here rather than in graph_construction.py so that a configuration is
# validated at load time without importing scikit-learn to do it.
STRATEGY_THRESHOLD = "threshold"
STRATEGY_KNN = "knn"
GRAPH_STRATEGIES = (STRATEGY_THRESHOLD, STRATEGY_KNN)
# Rows per similarity pass, and neighbours per row under the kNN strategy.
DEFAULT_GRAPH_BLOCK = 1024
DEFAULT_KNN_K = 15

# Canonical schema written by ingest, in order.
CANONICAL_FIELDS = [PAPER_ID_FIELD,
                    "authors", "year", "title", "journal", "volume", "issue",
                    "pages", "doi", "url", "abstract"]


def source_field_name(canonical: str) -> str:
    """The ``[source.fields]`` key that supplies ``canonical``."""
    return SOURCE_FIELD_ALIASES.get(canonical, canonical)


def check_strategy(value, where: str) -> str:
    """Validate a graph-construction strategy, naming the known ones if it is not.

    A misspelt or invented strategy must be refused where it is written, not
    discovered halfway through a pass over the embeddings.
    """
    if not isinstance(value, str) or value not in GRAPH_STRATEGIES:
        raise ConfigError(
            f"{where} must be one of "
            + ", ".join(repr(name) for name in GRAPH_STRATEGIES)
            + f", not {value!r}")
    return value


def check_positive_int(value, where: str) -> int:
    """Validate a count knob, naming the key when it is not a positive integer.

    ``bool`` is an ``int`` in Python, so ``knn_k = true`` would otherwise read
    as one neighbour.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer, not {value!r}")
    if value < 1:
        raise ConfigError(f"{where} must be at least 1, not {value!r}")
    return value


def check_non_negative_int(value, where: str) -> int:
    """Validate a knob that may legitimately be zero (a random seed, say)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer, not {value!r}")
    if value < 0:
        raise ConfigError(f"{where} must not be negative, not {value!r}")
    return value


def check_number(value, where: str, *, minimum=None, positive: bool = False,
                 finite: bool = False) -> float:
    """Validate a real-valued knob, naming the key when it is not one.

    TOML gives back ``int`` for ``1`` and ``float`` for ``1.0``; both are fine
    here, but ``true`` is neither however much Python disagrees.  TOML also
    accepts ``inf``; with ``finite`` that is refused too — a threshold of
    ``inf`` is a graph with no edge in it.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number, not {value!r}")
    number = float(value)
    if number != number:                                          # NaN
        raise ConfigError(f"{where} must be a number, not {value!r}")
    if finite and number in (float("inf"), float("-inf")):
        raise ConfigError(f"{where} must be a finite number, not {value!r}")
    if positive and number <= 0:
        raise ConfigError(f"{where} must be greater than 0, not {value!r}")
    if minimum is not None and number < minimum:
        raise ConfigError(f"{where} must be at least {minimum}, not {value!r}")
    return number


# ── Helpers ──────────────────────────────────────────────────────────────────

def _deep_merge(base: dict, override: dict, path: str = "") -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        here = f"{path}.{key}" if path else key
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value, here)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return slug or "corpus"


def _config_path_from_argv(argv: list[str] | None) -> str | None:
    """Pick ``--config PATH`` / ``--config=PATH`` out of a command line."""
    argv = sys.argv[1:] if argv is None else list(argv)
    for i, token in enumerate(argv):
        if token == "--config":
            if i + 1 < len(argv):
                return argv[i + 1]
            raise ConfigError("--config requires a path argument")
        if token.startswith("--config="):
            return token.split("=", 1)[1]
    return None


def _relative_if_below_cwd(path: Path) -> str:
    """Render an absolute path relative to the cwd when it sits underneath it.

    Keeps the paths the scripts print ("Written Mini.csv") short and relative.
    """
    try:
        rel = os.path.relpath(path, Path.cwd())
    except ValueError:                       # different drive on Windows
        return str(path)
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        return str(path)
    return rel


# ── The resolved configuration ───────────────────────────────────────────────

class CorpusConfig:
    """A resolved corpus definition.  Construct it with :func:`load_config`."""

    def __init__(self, data: dict, config_path: Path | None, base_dir: Path):
        self._data = data
        self.config_path = config_path
        self.base_dir = base_dir

        corpus = data["corpus"]
        self.name = str(corpus.get("name") or DEFAULTS["corpus"]["name"])
        self.slug = str(corpus.get("slug") or _slugify(self.name))
        self.prefix = str(corpus.get("prefix") or self.name)
        self.output_dir = (base_dir / str(corpus.get("output_dir") or ".")).resolve()

    # -- generic access -------------------------------------------------------

    def get(self, dotted: str, default=None):
        """Read a value by dotted path, e.g. ``cfg.get("spaces.lexical.min_df")``."""
        node = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return default if node is None else node

    def require(self, dotted: str):
        """Like :meth:`get`, but raises :class:`ConfigError` naming a missing key."""
        value = self.get(dotted)
        if value is None or value == "":
            raise ConfigError(
                f"{self._where()}: missing required key '{dotted}'"
            )
        return value

    def as_dict(self) -> dict:
        return copy.deepcopy(self._data)

    def _where(self) -> str:
        return str(self.config_path) if self.config_path else "(no configuration file)"

    # -- paths ----------------------------------------------------------------

    def input_path(self, relative: str) -> str:
        """Resolve a user-supplied *input* path against the config directory."""
        p = Path(relative)
        if p.is_absolute():
            return str(p)
        return _relative_if_below_cwd((self.base_dir / p).resolve())

    def artifact(self, key: str) -> str:
        """Resolve a derived artifact's path under the corpus output directory."""
        if key not in ARTIFACT_TEMPLATES:
            raise ConfigError(f"unknown artifact key '{key}'")

        override = (self.get("artifacts") or {}).get(key)
        if override:
            name = str(override)
        elif key == "source_with_abstracts":
            src = Path(str(self.require("source.path")))
            name = f"{src.stem}_abstracts{src.suffix or '.csv'}"
        else:
            name = ARTIFACT_TEMPLATES[key].format(prefix=self.prefix)

        p = Path(name)
        if p.is_absolute():
            return str(p)
        return _relative_if_below_cwd((self.output_dir / p).resolve())

    @property
    def source_path(self) -> str:
        """The bibliographic export this corpus is ingested from."""
        return self.input_path(str(self.require("source.path")))

    @property
    def output_dir_path(self) -> str:
        return _relative_if_below_cwd(self.output_dir)

    def ensure_output_dir(self) -> str:
        os.makedirs(self.output_dir, exist_ok=True)
        return self.output_dir_path

    # -- field mapping --------------------------------------------------------

    @property
    def fields(self) -> dict[str, str]:
        """Canonical field name → column name in the source export."""
        return dict(self.get("source.fields") or {})

    def field(self, canonical: str) -> str:
        """Source column supplying ``canonical``.

        Raises when the mapping does not declare it — a silent empty column is
        worse than a refusal.  ``paper_id`` resolves through ``[source.fields].key``
        (see :data:`SOURCE_FIELD_ALIASES`).
        """
        declared = source_field_name(canonical)
        mapping = self.fields
        if declared not in mapping or not mapping[declared]:
            raise ConfigError(
                f"{self._where()}: field mapping has no column for "
                f"'{canonical}' (set [source.fields].{declared})"
            )
        return str(mapping[declared])

    def optional_field(self, canonical: str) -> str | None:
        value = self.fields.get(source_field_name(canonical))
        return str(value) if value else None

    @property
    def id_source_column(self) -> str:
        """Source column carrying the stable paper identifier.

        There is no fallback: a corpus that declares no key column cannot be
        ingested, because every paper's identity would then be its row number.
        """
        return self.field(PAPER_ID_FIELD)

    # -- representation spaces ------------------------------------------------

    def space_enabled(self, name: str) -> bool:
        """Whether ``[spaces.<name>].enabled`` switches that space on."""
        if name not in SPACE_NAMES:
            raise ConfigError(f"unknown representation space '{name}'")
        return self.get(f"spaces.{name}.enabled", True) is True

    @property
    def enabled_spaces(self) -> list[str]:
        """The enabled spaces, in :data:`SPACE_NAMES` order."""
        return [name for name in SPACE_NAMES if self.space_enabled(name)]

    # -- OpenAlex identity and credentials ------------------------------------

    @property
    def openalex_contact(self) -> str:
        """Contact address sent to OpenAlex (polite pool).  No baked-in default."""
        contact = self.get("openalex.contact")
        if not contact:
            raise ConfigError(
                "OpenAlex needs a contact address: set [openalex].contact in "
                f"{CONFIG_FILENAME} before running a stage that queries OpenAlex "
                "(it identifies you to the API's polite pool). "
                f"Configuration in use: {self._where()}."
            )
        return str(contact)

    @property
    def openalex_api_key(self) -> str | None:
        """The API key, read from the configured env var or key file, or None.

        The key itself is never stored in the configuration — only where to
        find it — so a corpus.toml stays safe to commit.
        """
        env_name = self.get("openalex.api_key_env")
        if env_name:
            value = os.environ.get(str(env_name), "").strip()
            if value:
                return value
        key_file = self.get("openalex.api_key_file")
        if key_file:
            try:
                with open(self.input_path(str(key_file))) as f:
                    value = f.read().strip()
            except (FileNotFoundError, IsADirectoryError, PermissionError):
                return None
            return value or None
        return None

    def openalex_user_agent(self) -> str:
        return f"{self.name}Pipeline/1.0 (mailto:{self.openalex_contact})"

    # -- provenance -----------------------------------------------------------

    def record_resolved(self) -> str:
        """Write the resolved configuration next to the outputs it produced."""
        target = self.artifact("resolved_config")
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config_file": str(self.config_path) if self.config_path else None,
            "corpus": {"name": self.name, "slug": self.slug, "prefix": self.prefix,
                       "output_dir": self.output_dir_path},
            "resolved": self.as_dict(),
        }
        os.makedirs(self.output_dir, exist_ok=True)
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
        os.replace(tmp, target)
        return target

    def __repr__(self) -> str:                                   # pragma: no cover
        return (f"CorpusConfig(name={self.name!r}, "
                f"config={self._where()!r}, out={self.output_dir_path!r})")


# ── Loading ──────────────────────────────────────────────────────────────────

def find_config(path: str | os.PathLike | None = None,
                argv: list[str] | None = None,
                cwd: str | os.PathLike | None = None) -> Path | None:
    """Locate the configuration file, or return None when there is none."""
    explicit = path if path is not None else _config_path_from_argv(argv)
    if explicit is None:
        explicit = os.environ.get(CONFIG_ENV_VAR) or None

    root = Path(cwd) if cwd is not None else Path.cwd()

    if explicit:
        candidate = Path(explicit)
        if not candidate.is_absolute():
            candidate = root / candidate
        if not candidate.is_file():
            raise ConfigError(f"{candidate}: configuration file not found")
        return candidate

    default = root / CONFIG_FILENAME
    return default if default.is_file() else None


def load_config(path: str | os.PathLike | None = None,
                argv: list[str] | None = None,
                cwd: str | os.PathLike | None = None) -> CorpusConfig:
    """Resolve the corpus configuration.  Raises :class:`ConfigError` on any problem."""
    config_path = find_config(path, argv=argv, cwd=cwd)

    if config_path is None:
        # No fallback corpus: a run with nothing configured refuses, naming
        # every way a configuration could have been given.
        root = Path(cwd) if cwd is not None else Path.cwd()
        raise ConfigError(
            f"no corpus configuration: write {CONFIG_FILENAME} in {root}, pass "
            f"--config PATH, or set {CONFIG_ENV_VAR} (see docs/corpus.example.toml)")

    try:
        with open(config_path, "rb") as f:
            user = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{config_path}: invalid TOML — {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"{config_path}: cannot be read — {exc}") from exc

    if not isinstance(user, dict):                               # pragma: no cover
        raise ConfigError(f"{config_path}: top level must be a table")

    unknown = sorted(set(user) - set(DEFAULTS))
    if unknown:
        print(f"  warning: {config_path}: ignoring unknown section(s): "
              f"{', '.join(unknown)}", file=sys.stderr)

    merged = _deep_merge(DEFAULTS, user)
    # The field mapping is replaced, never merged: a config that maps ten fields
    # and omits the eleventh must fail the guard below, not silently inherit the
    # default export's column name for it.
    declared_fields = (user.get("source") or {}).get("fields")
    if declared_fields is not None:
        merged["source"]["fields"] = copy.deepcopy(declared_fields)
    cfg = CorpusConfig(merged, config_path, config_path.parent.resolve())

    # A configuration file must say what it is a configuration *for*.  Every
    # other key falls back to a default; this one cannot.
    if not (user.get("source") or {}).get("path"):
        raise ConfigError(f"{config_path}: missing required key 'source.path'")

    # Every canonical field must be mapped, the identifier included: without
    # [source.fields].key a paper's identity would be its row number, which is
    # exactly what the identity layer exists to eliminate.
    missing_fields = [source_field_name(f) for f in CANONICAL_FIELDS
                      if not cfg.fields.get(source_field_name(f))]
    if missing_fields:
        raise ConfigError(
            f"{config_path}: field mapping is missing "
            f"{', '.join(f'[source.fields].{f}' for f in missing_fields)}"
        )

    _check_spaces(user, cfg, config_path)
    _check_viewer(user, cfg, config_path)
    _check_annotation(user, cfg, config_path)

    return cfg


# [spaces.<name>] knobs that must be finite numbers: a threshold that is a
# string fails mid-run, and one that is ``inf`` or ``nan`` draws nothing.
_SPACE_NUMBERS = ("threshold", "viewer_min", "viewer_default")


def _check_spaces(user: dict, cfg: CorpusConfig, where) -> None:
    """Refuse a ``[spaces]`` section that would silently not say what it means.

    * ``[spaces]`` entries must be tables named after a known space: a bare
      ``semantic = false`` or a misspelt ``[spaces.lexcial]`` would otherwise
      merge without effect, and the space the user switched off would stay on.
    * A key inside a known space that is not one of its settings — a misspelt
      ``enable = false`` — merges in and is never read, so it is warned about
      exactly as an unknown top-level section is.
    * ``enabled`` must be a boolean: ``enabled = "false"`` is a non-empty
      string and would read as on.
    * ``strategy`` must name a strategy that exists, and ``knn_k`` and ``block``
      must be positive integers — a graph built from ``strategy = "ann"`` or
      ``knn_k = 0`` is not a graph the user asked for.
    * ``threshold``, ``viewer_min`` and ``viewer_default`` must be finite
      numbers and ``viewer_steps`` a list of them — otherwise the stage that
      reads one fails mid-run, or the viewer draws nothing.
    * At least one space must be enabled — there would be nothing to build a
      graph from.
    """
    declared = user.get("spaces")
    if declared is not None:
        if not isinstance(declared, dict):
            raise ConfigError(
                f"{where}: [spaces] must be a table of [spaces.<name>] tables, "
                f"not {declared!r}")
        known = ", ".join(SPACE_NAMES)
        for name, value in declared.items():
            if name not in SPACE_NAMES:
                raise ConfigError(
                    f"{where}: [spaces.{name}] is not a representation space "
                    f"(known spaces: {known})")
            if not isinstance(value, dict):
                raise ConfigError(
                    f"{where}: [spaces].{name} must be a table — write "
                    f"[spaces.{name}] with enabled = true or false, not "
                    f"{name} = {value!r}")
            unknown = sorted(set(value) - set(DEFAULTS["spaces"][name]))
            if unknown:
                print(f"  warning: {where}: ignoring unknown key(s) in "
                      f"[spaces.{name}]: {', '.join(unknown)}", file=sys.stderr)
    for name in SPACE_NAMES:
        value = cfg.get(f"spaces.{name}.enabled", True)
        if not isinstance(value, bool):
            raise ConfigError(
                f"{where}: [spaces.{name}].enabled must be true or false, "
                f"not {value!r}")
        check_strategy(cfg.get(f"spaces.{name}.strategy", STRATEGY_THRESHOLD),
                       f"{where}: [spaces.{name}].strategy")
        check_positive_int(cfg.get(f"spaces.{name}.knn_k", DEFAULT_KNN_K),
                           f"{where}: [spaces.{name}].knn_k")
        check_positive_int(cfg.get(f"spaces.{name}.block", DEFAULT_GRAPH_BLOCK),
                           f"{where}: [spaces.{name}].block")
        for key in _SPACE_NUMBERS:
            value = cfg.get(f"spaces.{name}.{key}")
            if value is not None:
                check_number(value, f"{where}: [spaces.{name}].{key}", finite=True)
        steps = cfg.get(f"spaces.{name}.viewer_steps")
        if steps is not None:
            if not isinstance(steps, list):
                raise ConfigError(f"{where}: [spaces.{name}].viewer_steps must "
                                  f"be a list of numbers, not {steps!r}")
            for step in steps:
                check_number(step, f"{where}: [spaces.{name}].viewer_steps",
                             finite=True)
    if not cfg.enabled_spaces:
        raise ConfigError(
            f"{where}: [spaces] enables no representation space — set "
            + ", ".join(f"[spaces.{name}].enabled" for name in SPACE_NAMES)
            + " so that at least one is true")


# [viewer] knob → how it is validated.  A scale gate that is not a number is a
# gate that never fires, and a viewer that silently draws no edges because
# `max_display_edges = 0` merged in is worse than a refusal at load.
# The year range may also be left unset: it is then the corpus's own.
_VIEWER_OPTIONAL_INTS = ("year_min", "year_max")
_VIEWER_POSITIVE_INTS = ("min_shared_keywords",
                         "min_shared_refs", "layout_min_nodes",
                         "max_display_edges", "max_embedded_edges",
                         "quadratic_max_nodes", "layout_n_neighbors",
                         "keyword_graph_min_docs",
                         "keyword_graph_min_cooccurrence")
_VIEWER_STEP_LISTS = ("keyword_steps", "coupling_steps")


def _check_viewer(user: dict, cfg: CorpusConfig, where) -> None:
    """Refuse a ``[viewer]`` section that would silently not say what it means.

    Same shape as :func:`_check_spaces`, and for the same reason: a misspelt key
    merges in, is never read, and the gate the user thought they had moved stays
    where it was.  The scale gates are validated here rather than in
    ``export_html.py`` so that a bad one is refused at load, before an export
    spends minutes building pools it will not be able to write.
    """
    declared = user.get("viewer")
    if declared is not None:
        if not isinstance(declared, dict):
            raise ConfigError(f"{where}: [viewer] must be a table, not {declared!r}")
        unknown = sorted(set(declared) - set(DEFAULTS["viewer"]))
        if unknown:
            print(f"  warning: {where}: ignoring unknown key(s) in [viewer]: "
                  f"{', '.join(unknown)}", file=sys.stderr)

    for key in _VIEWER_OPTIONAL_INTS:
        value = cfg.get(f"viewer.{key}")
        if value is not None:
            check_positive_int(value, f"{where}: [viewer].{key}")
    # Equal bounds are allowed — a single-year corpus may pin its one year,
    # and the colour ramp divides by max(span, 1) — but an inverted range
    # would colour every paper by a ramp running backwards.
    year_min, year_max = cfg.get("viewer.year_min"), cfg.get("viewer.year_max")
    if year_min is not None and year_max is not None and year_max < year_min:
        raise ConfigError(
            f"{where}: [viewer].year_max ({year_max}) is before "
            f"[viewer].year_min ({year_min}) — swap them, or leave either unset "
            "to take the corpus's own")
    for key in _VIEWER_POSITIVE_INTS:
        check_positive_int(cfg.get(f"viewer.{key}", DEFAULTS["viewer"][key]),
                           f"{where}: [viewer].{key}")
    check_non_negative_int(
        cfg.get("viewer.layout_random_state", DEFAULTS["viewer"]["layout_random_state"]),
        f"{where}: [viewer].layout_random_state")
    check_number(cfg.get("viewer.layout_min_dist", DEFAULTS["viewer"]["layout_min_dist"]),
                 f"{where}: [viewer].layout_min_dist", minimum=0.0)
    check_number(cfg.get("viewer.layout_scale", DEFAULTS["viewer"]["layout_scale"]),
                 f"{where}: [viewer].layout_scale", positive=True)
    for key in _VIEWER_STEP_LISTS:
        steps = cfg.get(f"viewer.{key}", DEFAULTS["viewer"][key])
        if not isinstance(steps, list):
            raise ConfigError(f"{where}: [viewer].{key} must be a list of "
                              f"numbers, not {steps!r}")
        for step in steps:
            check_number(step, f"{where}: [viewer].{key}")


def _parse_year(value) -> int | None:
    """A year cell as an integer, or None for a blank or unparsable one."""
    text = str(value if value is not None else "").strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return int(number)


def year_range(cfg: CorpusConfig, years) -> tuple[int, int]:
    """The year-colour range: ``[viewer].year_min`` / ``year_max`` when set.

    A bound left unset is the corpus's own — the min (or max) of ``years``, the
    ``year`` column of the table being exported, blanks and unparsable cells
    ignored.  A corpus with no years at all gets a one-year span (every node is
    then drawn in the no-year colour anyway), never an error.
    """
    configured_min = cfg.get("viewer.year_min")
    configured_max = cfg.get("viewer.year_max")
    parsed = [y for y in (_parse_year(v) for v in years) if y is not None]
    low = (int(configured_min) if configured_min is not None
           else min(parsed) if parsed else None)
    high = (int(configured_max) if configured_max is not None
            else max(parsed) if parsed else None)
    if low is None and high is None:
        return 0, 0
    if low is None:
        low = high
    if high is None:
        high = low
    return low, high


# Annotation vocabulary.  One set of stances everywhere — sources, the NLI
# table, the viewer and the pages — so no consumer translates between dialects.
STANCES = ("supports", "opposes", "neutral")
# The one annotation source format the framework reads: JSONL, one record per
# paper and claim (documented in annotation.py).
ANNOTATION_FORMATS = ("jsonl",)
# The NLI table is exposed as a source under this name; a configured source may
# not take it.
NLI_SOURCE_NAME = "nli"
_ANNOTATION_KEYS = ("enabled", "claims", "nli_model", "nli_label", "sources")
_CLAIM_KEYS = ("key", "topic", "pro", "con", "label")
_CLAIM_REQUIRED = ("key", "topic", "pro", "con")
_SOURCE_KEYS = ("name", "label", "path", "format")
_KEY_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


def _source_format(entry: dict) -> str | None:
    """The declared format, or the one the path's extension implies."""
    declared = entry.get("format")
    if declared is not None:
        return str(declared).lower()
    suffix = Path(str(entry.get("path") or "")).suffix.lower().lstrip(".")
    return suffix or None


def _check_annotation(user: dict, cfg: CorpusConfig, where) -> None:
    """Refuse an ``[annotation]`` section that is switched on but cannot work.

    Off (the default) only ``enabled`` itself is checked: a disabled plugin is
    not read any further, here or anywhere else.  On, the claim set and every
    source are validated now, so a broken one is refused at load rather than
    discovered by an export that has already spent minutes building pools:

    * ``enabled`` must be a boolean — ``"false"`` is a non-empty string;
    * there must be at least one claim, each a table with a non-empty ``key``,
      ``topic``, ``pro`` and ``con``, and no two claims may share a key;
    * every source must be a table with a ``name`` and a ``path``, names must be
      unique and may not be the NLI table's, and its format — declared, or
      implied by the path's extension — must be one the framework reads.
    """
    declared = user.get("annotation")
    if declared is not None:
        if not isinstance(declared, dict):
            raise ConfigError(f"{where}: [annotation] must be a table, not {declared!r}")
        unknown = sorted(set(declared) - set(_ANNOTATION_KEYS))
        if unknown:
            print(f"  warning: {where}: ignoring unknown key(s) in [annotation]: "
                  f"{', '.join(unknown)}", file=sys.stderr)

    enabled = cfg.get("annotation.enabled", False)
    if not isinstance(enabled, bool):
        raise ConfigError(
            f"{where}: [annotation].enabled must be true or false, not {enabled!r}")
    if not enabled:
        return

    claims = cfg.get("annotation.claims", [])
    if not isinstance(claims, list) or not claims:
        raise ConfigError(
            f"{where}: [annotation] is enabled but declares no claims — add one "
            "[[annotation.claims]] table (key, topic, pro, con) per claim, or set "
            "[annotation].enabled = false")
    seen: set[str] = set()
    for n, claim in enumerate(claims, 1):
        here = f"{where}: [[annotation.claims]] #{n}"
        if not isinstance(claim, dict):
            raise ConfigError(f"{here} must be a table, not {claim!r}")
        for field in _CLAIM_REQUIRED:
            value = claim.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"{here} needs a non-empty string '{field}'")
        if claim.get("label") is not None and not isinstance(claim["label"], str):
            raise ConfigError(f"{here}: 'label' must be a string")
        key = claim["key"]
        if not _KEY_PATTERN.fullmatch(key):
            raise ConfigError(
                f"{here}: key {key!r} must be letters, digits, '_', '.' or '-' "
                "(it names the <key>__stance column)")
        if key in seen:
            raise ConfigError(f"{where}: [annotation] declares claim key {key!r} twice")
        seen.add(key)
        extra = sorted(set(claim) - set(_CLAIM_KEYS))
        if extra:
            print(f"  warning: {here}: ignoring unknown key(s): {', '.join(extra)}",
                  file=sys.stderr)

    for field in ("nli_model", "nli_label"):
        value = cfg.get(f"annotation.{field}")
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{where}: [annotation].{field} must be a non-empty string")

    sources = cfg.get("annotation.sources", [])
    if not isinstance(sources, list):
        raise ConfigError(f"{where}: [annotation].sources must be a list of tables, "
                          f"not {sources!r}")
    names: set[str] = set()
    for n, entry in enumerate(sources, 1):
        here = f"{where}: [[annotation.sources]] #{n}"
        if not isinstance(entry, dict):
            raise ConfigError(f"{here} must be a table, not {entry!r}")
        for field in ("name", "path"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"{here} needs a non-empty string '{field}'")
        name = entry["name"]
        if name == NLI_SOURCE_NAME:
            raise ConfigError(
                f"{here}: the name {name!r} is reserved for the NLI table "
                f"({cfg.artifact('annotations')})")
        if name in names:
            raise ConfigError(f"{where}: [annotation] declares source {name!r} twice")
        names.add(name)
        fmt = _source_format(entry)
        if fmt not in ANNOTATION_FORMATS:
            raise ConfigError(
                f"{here} ({name}): unknown source format {fmt!r} — annotation "
                "sources are JSONL, one {\"paper_id\", \"claim\", \"stance\"} "
                "record per line (see annotation.py); convert other shapes "
                "with a corpus-local adapter")
        extra = sorted(set(entry) - set(_SOURCE_KEYS))
        if extra:
            print(f"  warning: {here}: ignoring unknown key(s): {', '.join(extra)}",
                  file=sys.stderr)


_CACHE: dict[tuple, CorpusConfig] = {}


def load_or_exit(path: str | os.PathLike | None = None) -> CorpusConfig:
    """Script entry point: resolve the configuration or exit non-zero.

    Called at import time by every pipeline script, so an unusable
    configuration stops the run before a single byte is written.
    """
    key = (str(path) if path else None, os.getcwd(), tuple(sys.argv[1:]),
           os.environ.get(CONFIG_ENV_VAR))
    if key in _CACHE:
        return _CACHE[key]
    try:
        cfg = load_config(path)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    _CACHE[key] = cfg
    return cfg


def add_config_argument(parser) -> None:
    """Register ``--config`` so every converted script documents and accepts it.

    Also switches the parser off prefix matching.  The configuration is resolved
    at import time by scanning ``sys.argv`` for the exact flag, so an
    abbreviation argparse would happily accept (``--conf other.toml``) would be
    ignored by the resolver and the script would silently run against the
    defaults.  Refusing abbreviations keeps the two in step.
    """
    parser.allow_abbrev = False
    parser.add_argument(
        "--config", metavar="PATH", default=None,
        help=f"corpus configuration file (default: ./{CONFIG_FILENAME} if present)")


def fail(message: str) -> None:
    """Refuse to run a stage, non-zero, before doing any work."""
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def model_load_failure(what: str, exc: BaseException, *,
                       local: bool = False) -> str:
    """The refusal for a model that could not be loaded.

    Names the model and ``HF_HUB_OFFLINE``: offline, a model missing from the
    local HuggingFace cache cannot be fetched, and that is the usual cause.
    The framework never sets the variable itself, never retries and never
    falls back to another model — it says what failed and stops.

    An ImportError is a missing library, not a missing model; ``local`` marks
    a model read from a local directory, which no cache or download concerns.
    """
    detail = (str(exc).strip().splitlines() or [""])[0]
    if isinstance(exc, ImportError):
        return (f"cannot load {what}: missing dependency — {type(exc).__name__}: "
                f"{detail}; run uv sync. Nothing was written")
    if local:
        return (f"cannot load {what}: {type(exc).__name__}: {detail} — the "
                "directory is unreadable or incomplete; re-run the step that "
                "wrote it, or point the configuration at a complete one. "
                "Nothing was written; no other model was tried")
    offline = os.environ.get("HF_HUB_OFFLINE", "")
    state = (f"HF_HUB_OFFLINE={offline} is set, so nothing can be downloaded"
             if offline and offline.lower() not in ("0", "false", "no", "")
             else "HF_HUB_OFFLINE is not set, so the download itself failed")
    return (f"cannot load {what}: {type(exc).__name__}: {detail} — {state}. "
            "Put the model in the local HuggingFace cache by running this once "
            "with network access and HF_HUB_OFFLINE unset (or point the "
            "configuration at a model that is cached). Nothing was written; no "
            "other model was tried")


if __name__ == "__main__":                                       # pragma: no cover
    # `uv run python3 -m corpus_network.corpus_config` prints what the pipeline would use.
    cfg = load_or_exit()
    print(f"configuration: {cfg._where()}")
    print(f"corpus:        {cfg.name} (slug {cfg.slug}, prefix {cfg.prefix})")
    print(f"output dir:    {cfg.output_dir_path}")
    print(f"spaces:        {', '.join(cfg.enabled_spaces)}")
    print(f"source:        {cfg.source_path}")
    print("artifacts:")
    for artifact_key in ARTIFACT_TEMPLATES:
        print(f"  {artifact_key:24s} {cfg.artifact(artifact_key)}")
    if cfg.get("annotation.enabled", False):
        keys = [c["key"] for c in cfg.get("annotation.claims", [])]
        names = [s["name"] for s in cfg.get("annotation.sources", [])]
        print(f"annotation:    on — claims {', '.join(keys)}; sources "
              f"{', '.join([NLI_SOURCE_NAME, *names])}")
    else:
        print("annotation:    off ([annotation].enabled = false)")
    contact = cfg.get("openalex.contact")
    print(f"openalex contact: {contact or '(not configured — network stages refuse)'}")

"""
Shared loader for the comparison family (CAP-11).

The scripts that compare the graphs of every representation space and the
bibliographic-coupling graph side by side (``compare_three_graphs.py``,
``compare_fixed_density.py``, ``compare_knn.py``, ``threshold_sweep.py``) get
their inputs from :func:`load`, never from a filename of their own:

* each *enabled and built* space's array, proven against the index's
  ``paper_id`` sequence with the alignment guard (through
  :func:`analysis_record.check_space`);
* the coupling matrix, proven the same way;
* the reason every column that is *not* there was skipped — a disabled space,
  an unbuilt array, an unbuilt coupling matrix.

A diverged or unrecorded array or matrix is refused non-zero, and every guard
runs before anything is loaded, so a refusal builds no graph and writes
nothing.  When no column is left at all the run is refused too.

Every graph is scored in a cosine space, which this module names:
:func:`scoring_space` — a space's graph in that space, the coupling graph (which
has none of its own) in the semantic space.  When the semantic space is absent
the coupling column keeps its structural rows and its silhouette and
Davies--Bouldin are ``--``, with the reason stated.

Columns are rendered in :data:`COLUMN_ORDER` (coupling, lexical, semantic,
fine-tuned), the order the comparison tables have always had.

The pairwise scripts (``compare_graphs.py``, ``compare_communities.py``,
``compare_nodes.py`` and the four ``plot_*_vs_threshold.py`` sweeps) compare two
spaces named with ``--spaces A B`` and get them from :func:`load_pair`, which
guards and loads only those two and refuses — never drops — a member that is
disabled, unbuilt, diverged or unrecorded.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from corpus_network import alignment
from corpus_network import analysis_record
from corpus_network import corpus_config
from corpus_network import paper_identity

COUPLING = "coupling"
#: The column the coupling graph is scored in: it has no cosine space of its own.
COUPLING_SCORED_IN = "semantic"
#: The order columns are rendered in.
COLUMN_ORDER = (COUPLING, "lexical", "semantic", "finetuned")
COUPLING_BUILD_STEP = "compute_coupling.py"
COUPLING_KEY = f"[artifacts].{alignment.COUPLING_ARTIFACT[0]}"

LABELS = {
    COUPLING: "Coupling",
    "lexical": "TF-IDF",
    "semantic": "SPECTER2",
    "finetuned": "Fine-tuned",
}
COLORS = {
    COUPLING: "#2ca02c",
    "lexical": "#9467bd",
    "semantic": "#1f77b4",
    "finetuned": "#d62728",
}

NA = "--"


def label(column: str) -> str:
    """Display name of a column: Coupling / TF-IDF / SPECTER2 / Fine-tuned."""
    return LABELS[column]


def scoring_space(column: str) -> str:
    """The space a column's communities are scored in (coupling → semantic)."""
    if column == COUPLING:
        return COUPLING_SCORED_IN
    if column not in corpus_config.SPACE_NAMES:
        raise KeyError(f"'{column}' is not a comparison column")
    return column


def threshold(cfg, space: str, override: float | None = None) -> float:
    """``override`` when given, else ``[spaces.<space>].threshold``."""
    if override is not None:
        return float(override)
    return float(cfg.get(f"spaces.{space}.threshold"))


def output_path(cfg, flag_value: str | None, default_name: str) -> str:
    """An explicit flag as given; otherwise ``default_name`` under the output dir."""
    if flag_value:
        return flag_value
    return os.path.normpath(os.path.join(cfg.output_dir_path, default_name))


def ensure_parent(path: str) -> str:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path


def tex_escape(text: str) -> str:
    """Escape LaTeX's special characters in free text (reasons, paths)."""
    repl = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
            "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
            "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
            "—": "---", "≥": r"$\geq$"}
    return "".join(repl.get(ch, ch) for ch in text)


# ── Loading ──────────────────────────────────────────────────────────────────

@dataclass
class Loaded:
    """What a comparison has to work with."""
    index: str
    paper_ids: list[str]
    #: Present spaces, in :data:`corpus_config.SPACE_NAMES` order.
    spaces: dict[str, np.ndarray]
    paths: dict[str, str]
    coupling: object | None                   # scipy.sparse matrix, or None
    coupling_path: str | None
    #: Column → why it is not there.
    skipped: dict[str, str] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.paper_ids)

    @property
    def columns(self) -> list[str]:
        """The present columns, in :data:`COLUMN_ORDER`."""
        return [c for c in COLUMN_ORDER
                if (c == COUPLING and self.coupling is not None) or c in self.spaces]

    def scoring(self, column: str) -> np.ndarray | None:
        """The array ``column``'s communities are scored in, or None."""
        return self.spaces.get(scoring_space(column))

    def scored_in(self, column: str) -> str | None:
        """Name of the space ``column`` is scored in, or None when it is absent."""
        return scoring_space(column) if self.scoring(column) is not None else None

    def scoring_gaps(self) -> dict[str, str]:
        """Present column → why its silhouette / Davies--Bouldin cannot be scored."""
        out = {}
        for column in self.columns:
            if self.scoring(column) is None:
                space = scoring_space(column)
                out[column] = (f"the {label(column)} graph is scored in the {space} "
                               f"space, which is not loaded "
                               f"({self.skipped.get(space, 'not requested')}); its "
                               "silhouette and Davies--Bouldin are --")
        return out

    def notes(self) -> list[str]:
        """One line per skipped column and per unscorable column."""
        lines = [f"{label(c)} omitted: {self.skipped[c]}"
                 for c in COLUMN_ORDER if c in self.skipped]
        lines += list(self.scoring_gaps().values())
        return lines

    def scored_in_row(self) -> list[str]:
        """The "Scored in" cell of each present column."""
        return [self.scored_in(c) or NA for c in self.columns]

    def legend_label(self, column: str) -> str:
        """A plot label naming the column and the space it is scored in."""
        space = self.scored_in(column)
        return f"{label(column)} (scored in {space or 'no space'})"


def _index_ids(cfg) -> tuple[str, list[str]]:
    index_path = cfg.artifact("index")
    if not os.path.exists(index_path):
        corpus_config.fail(f"{index_path} not found — it names the papers the "
                           "arrays' rows are; write it with "
                           "embed_specter2.py --index-only")
    rows = paper_identity.read_table(index_path)
    ids = [str(row.get(paper_identity.ID_COLUMN) or "").strip() for row in rows]
    if not ids or not all(ids):
        corpus_config.fail(
            f"{index_path} carries no verified paper_id for every row, so no array "
            "can be proven to describe these papers in this order — run "
            "migrate_identity.py")
    return index_path, ids


def load(cfg, *, coupling: bool = True, spaces=None, printer=print) -> Loaded:
    """Every enabled, built space and (optionally) the coupling matrix, guarded.

    ``spaces`` restricts both the guards and the loading to the named spaces
    (default: every space).  All guards run before anything is loaded.
    Refused non-zero: a missing or id-less index, a diverged or unrecorded
    array or matrix, and nothing left to compare.
    """
    index_path, ids = _index_ids(cfg)
    wanted = [s for s in corpus_config.SPACE_NAMES
              if spaces is None or s in spaces]

    checks: dict[str, alignment.Check] = {}
    skipped: dict[str, str] = {}
    for space in wanted:
        verdict = analysis_record.check_space(cfg, space, ids, requested=False,
                                              table=index_path)
        if isinstance(verdict, str):
            skipped[space] = verdict
        else:
            checks[space] = verdict

    coupling_check = None
    if coupling:
        check = alignment.check_artifact(cfg, alignment.COUPLING_ARTIFACT[0],
                                         COUPLING_KEY, ids)
        if check.status == alignment.NOT_BUILT:
            skipped[COUPLING] = (f"{COUPLING_KEY} has no matrix at {check.path} — "
                                 f"build it with {COUPLING_BUILD_STEP}")
        elif check.failed:
            corpus_config.fail(
                f"the coupling matrix {check.path} is not aligned with "
                f"{index_path}: " + "; ".join(check.problems)
                + f" — rebuild it with {COUPLING_BUILD_STEP}")
        else:
            coupling_check = check

    if not checks and coupling_check is None:
        corpus_config.fail(
            "nothing to compare — every column was skipped: "
            + "; ".join(f"{label(c)}: {skipped[c]}" for c in COLUMN_ORDER
                        if c in skipped)
            + ". Enable and build a space ("
            + ", ".join(f"[spaces.{s}].enabled" for s in wanted)
            + (f") or build the coupling matrix ({COUPLING_KEY})" if coupling else ")"))

    arrays, paths = {}, {}
    for space, check in checks.items():
        loaded = analysis_record.load_checked(check, space)
        arrays[space] = np.asarray(loaded.array, dtype=np.float32)
        paths[space] = loaded.path
    matrix = None
    if coupling_check is not None:
        import scipy.sparse as sp
        matrix = sp.load_npz(coupling_check.path)

    result = Loaded(index_path, ids, arrays, paths, matrix,
                    coupling_check.path if coupling_check else None, skipped)

    printer(f"Proven against {index_path} ({result.n} papers):")
    for space, array in arrays.items():
        printer(f"  {space:10s} {paths[space]} {array.shape}")
    if matrix is not None:
        printer(f"  {COUPLING:10s} {result.coupling_path} {matrix.shape} "
                f"({matrix.nnz} nnz)")
    for line in result.notes():
        printer(f"  {line}")
    return result


# ── Pairwise comparisons ─────────────────────────────────────────────────────
#
# The pairwise scripts (compare_graphs.py, compare_communities.py,
# compare_nodes.py and the plot_*_vs_threshold.py sweeps) compare exactly two
# spaces, A and B, named with --spaces.  A requested member is refused, never
# dropped: a pairwise comparison has nothing to compare with one side gone.

DEFAULT_PAIR = ("semantic", "finetuned")
#: The space whose thresholds come from the --tfidf-* flags; every other space
#: takes the plain ones.  TF-IDF cosines live on a much smaller scale.
LEXICAL = "lexical"
#: Default lexical sweep range of the plot_*_vs_threshold.py scripts.
TFIDF_SWEEP = (0.02, 0.30)


def add_pair_argument(parser) -> None:
    """Register ``--spaces A B`` (default ``semantic finetuned``)."""
    parser.add_argument(
        "--spaces", nargs=2, metavar=("A", "B"), default=list(DEFAULT_PAIR),
        choices=corpus_config.SPACE_NAMES,
        help="the two spaces to compare, A then B (default: "
             f"{' '.join(DEFAULT_PAIR)}; one of {', '.join(corpus_config.SPACE_NAMES)})")


def parse_pair(parser, args) -> tuple[str, str]:
    """The ``--spaces`` pair, or a usage error when both name one space."""
    a, b = args.spaces
    if a == b:
        parser.error(f"--spaces needs two different spaces, got '{a}' twice")
    return a, b


def pair_threshold(cfg, space: str, sim_override: float | None = None,
                   tfidf_override: float | None = None) -> float:
    """``space``'s cut: ``--tfidf-threshold`` for lexical, ``--threshold`` for
    the others, else ``[spaces.<space>].threshold``."""
    return threshold(cfg, space,
                     tfidf_override if space == LEXICAL else sim_override)


def sweep_range(space: str, sim_range, tfidf_range) -> tuple[float, float]:
    """The (min, max) a sweep covers for ``space``."""
    lo, hi = tfidf_range if space == LEXICAL else sim_range
    return float(lo), float(hi)


def load_pair(cfg, a: str, b: str, *, printer=print) -> Loaded:
    """The two named spaces, proven against the index's ``paper_id``s.

    Only ``a`` and ``b`` are guarded and loaded.  A member that is disabled or
    unbuilt is refused non-zero quoting the reason, as is a diverged or
    unrecorded one (by :func:`load`); every refusal comes before any graph is
    built, so nothing is written.
    """
    if a == b:
        corpus_config.fail(f"a pairwise comparison needs two different spaces, "
                           f"got '{a}' twice")
    lines: list[str] = []
    loaded = load(cfg, coupling=False, spaces=(a, b), printer=lines.append)
    for space in (a, b):
        if space in loaded.skipped:
            corpus_config.fail(
                f"the {space} space was asked for by --spaces but cannot be "
                f"compared: {loaded.skipped[space]}")
    for line in lines:
        printer(line)
    return loaded


def pair_title(a: str, b: str) -> str:
    """``SPECTER2 (semantic) vs. Fine-tuned (finetuned)``."""
    return f"{label(a)} ({a}) vs. {label(b)} ({b})"


def top_threshold_axis(ax, range_a, range_b, b: str, **label_kw):
    """When B's sweep range differs from A's, put B's thresholds on a top axis.

    B's curve is drawn at A's x positions (step *i* of both sweeps shares one
    x); the top axis maps them to B's own thresholds.  Returns the axis, or
    None when the ranges are equal (the plot then has one x axis, as before).
    """
    (a0, a1), (b0, b1) = range_a, range_b
    if (a0, a1) == (b0, b1):
        return None
    if a1 != a0 and b1 != b0:
        scale = (b1 - b0) / (a1 - a0)
    else:
        scale = 1.0

    def forward(x):
        return b0 + (np.asarray(x, dtype=float) - a0) * scale

    def inverse(x):
        return a0 + (np.asarray(x, dtype=float) - b0) / scale

    top = ax.secondary_xaxis("top", functions=(forward, inverse))
    top.set_xlabel(f"{label(b)} ({b}) cosine-similarity threshold", **label_kw)
    return top


def sweep_xlabel(a: str, ranges_differ: bool) -> str:
    if ranges_differ:
        return f"{label(a)} ({a}) cosine-similarity threshold"
    return "cosine-similarity threshold"

"""
Generate one HTML page per paper in the configured per-paper-page directory.

Pages are named for the paper's identifier — papers/{paper_id}.html — so a
paper's URL survives a re-ingest that moves its row.  Filenames are sanitised
for filesystem safety and derived only from the identifier, never from row
order.  Any page in the directory that this run did not write is removed,
which is what retires the positional `{row}.html` pages of earlier runs.

Annotation is a plugin (annotation.py), off by default.  Off, the pages carry
no annotation section, style or script and no annotation file is opened.  On,
each page lists the paper's stance on every configured claim from every loaded
source — the NLI table and each configured JSONL file — joined by identifier;
records naming a paper or claim this corpus does not contain are counted and
reported rather than dropped in silence.

The cluster rows a page lists come from analysis_record.METHODS: the columns
of every enabled representation space (lexical ones included), the keyword
columns, and the stance column only with annotation on; topic columns carry
their label files' text.

Inputs, the output directory and the link back to the viewer all come from the
corpus configuration (see corpus_config.py).

Usage:
    uv run python3 -m corpus_network.export_paper_pages
    uv run python3 -m corpus_network.export_paper_pages --config other_corpus.toml
"""
import argparse
import colorsys
import json
import os
import re
import pandas as pd

from corpus_network import analysis_record
from corpus_network import annotation
from corpus_network import corpus_config
from corpus_network import paper_identity

CFG = corpus_config.load_or_exit()

CLUSTERS_FILE        = CFG.artifact("clusters")
CANONICAL_FILE       = CFG.artifact("canonical")
OUTPUT_DIR           = CFG.artifact("paper_pages_dir")
# Artifacts that live alongside the pages and are emphatically not pages.  The
# stale sweep must never touch them, which matters when a corpus points
# paper_pages_dir at its output directory.
NOT_A_PAGE = {os.path.basename(CFG.artifact("graph_html")),
              os.path.basename(CFG.artifact("viewer_entry"))}

# The link back to the viewer — the same configuration keys export_html.py
# resolves, so the two exports cannot disagree about where the pages live or
# where "back" goes.
BACK_LINK = os.path.relpath(CFG.artifact("viewer_entry"),
                            os.path.abspath(OUTPUT_DIR)).replace(os.sep, "/")

STANCE_STYLE = {
    "supports": "background:#44dd88;border-color:#22bb66",
    "opposes":  "background:#ff4455;border-color:#cc2233",
    "neutral":  "background:#333348;border-color:#444460",
}

PAGE_CSS = """
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: #0e1117; color: #c8c8d8;
      font-family: "Segoe UI", system-ui, sans-serif;
      font-size: 0.95rem; line-height: 1.65;
      padding: 0 16px 64px;
    }
    nav {
      position: sticky; top: 0;
      background: rgba(14,17,23,0.97);
      border-bottom: 1px solid #1e2030;
      backdrop-filter: blur(6px);
      padding: 10px 20px;
      display: flex; align-items: center; gap: 12px;
      font-size: 0.82rem; color: #7070a0;
      z-index: 100;
    }
    nav a { color: #8888b8; text-decoration: none; }
    nav a:hover { color: #c0c0e0; text-decoration: underline; }
    nav .disabled { color: #2a2a4a; cursor: default; }
    nav .spacer { flex: 1; }
    nav .counter { color: #4a4a7a; }
    main { max-width: 800px; margin: 36px auto; }
    h1 { font-size: 1.3rem; font-weight: 600; color: #e0e0f0;
         line-height: 1.45; margin-bottom: 10px; }
    .meta { color: #6868a0; font-size: 0.85rem; margin-bottom: 3px; }
    .doi { font-size: 0.83rem; margin: 6px 0 28px; }
    .doi a { color: #5577cc; text-decoration: none; }
    .doi a:hover { text-decoration: underline; }
    section { margin-top: 30px; }
    section h2 {
      font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.09em;
      color: #4a4a90; margin-bottom: 10px; padding-bottom: 6px;
      border-bottom: 1px solid #1a1c2c;
    }
    .abstract p { color: #aaaacc; line-height: 1.8; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    td { padding: 6px 8px; border-bottom: 1px solid #16182a; vertical-align: middle; }
    td:first-child { color: #6060a0; width: 52%; }
    .badge {
      display: inline-block; padding: 2px 11px; border-radius: 12px;
      font-size: 0.77rem; font-weight: 500; color: #fff;
    }
    .noise { background: #333345 !important; color: #8888aa !important; }
"""

# The annotation plugin's share of a page — added only when it is on.
ANN_CSS = """
    .stance-badge {
      display: inline-block; padding: 2px 11px; border-radius: 12px;
      font-size: 0.77rem; font-weight: 500; color: #fff;
      border: 1px solid transparent;
    }
    .clf-table td:first-child { color: #6060a0; width: 46%; }
    .clf-table td:not(:first-child) { text-align: center; }
    .clf-table td[title] { cursor: help; }
    .clf-table thead th {
      color: #4a4a90; font-size: 0.72rem; font-weight: normal;
      text-transform: uppercase; letter-spacing: 0.05em;
      text-align: center; padding: 4px 8px;
      border-bottom: 1px solid #16182a;
    }
    .clf-table thead th:first-child { text-align: left; }
    /* Clickable badge → expands the model's justification underneath. */
    .clf-badge-click { cursor: pointer; }
    .clf-badge-click:hover { box-shadow: 0 0 0 2px rgba(150,150,255,0.5); }
    .clf-table tr.clf-reason td {
      color: #9a9ac8; font-size: 0.82rem; line-height: 1.65;
      text-align: left; width: auto;
      background: #12141f; padding: 9px 12px;
    }
    .clf-reason-src {
      display: block; color: #6060b8; font-size: 0.68rem;
      text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 3px;
    }
    .clf-hint {
      color: #43436f; font-size: 0.76rem; margin: -4px 0 10px;
      display: flex; align-items: baseline; gap: 10px;
    }
    .clf-hint button {
      background: none; border: 1px solid #2a2c48; border-radius: 4px;
      color: #6f6fb0; font: inherit; font-size: 0.74rem;
      padding: 1px 8px; cursor: pointer;
    }
    .clf-hint button:hover { border-color: #4a4c80; color: #a0a0e0; }
"""

ANN_JS = """
    function toggleReason(id) {
      const row = document.getElementById(id);
      if (row) row.hidden = !row.hidden;
    }
    function toggleAllReasons(btn) {
      const show = btn.dataset.open !== "1";
      document.querySelectorAll("tr.clf-reason").forEach(r => { r.hidden = !show; });
      btn.dataset.open = show ? "1" : "0";
      btn.textContent = show ? "hide all" : "show all";
    }
"""


def _is_exporter_page(name: str) -> bool:
    """Could this exporter have written a file of this name?

    Only two shapes: a positional ``{row}.html`` from before pages were named
    for their paper, and ``{sanitised identifier}.html``. Anything else in the
    directory — a graph, a viewer entry, a note someone left — was not written
    here and is not this run's to delete.
    """
    if not name.endswith(".html") or name in NOT_A_PAGE:
        return False
    stem = name[: -len(".html")]
    if not stem:
        return False
    return bool(re.fullmatch(r"\d+", stem)) or paper_identity.sanitize_id(stem) == stem


def esc(text: str) -> str:
    """Escape for use in HTML text and in double-quoted attributes."""
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def cluster_to_color(cid: int) -> str:
    if cid < 0:
        return "#333345"
    hue = (cid * 137.508) % 360
    r, g, b = colorsys.hls_to_rgb(hue / 360, 0.55, 0.70)
    return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"


def annotation_section(ann: dict, ann_row: dict) -> str:
    """The paper's stances: one row per claim, one column per source.

    A badge with a reason toggles a full-width row holding it.
    """
    labels = ann["labels"]
    n_cols = 1 + len(ann["sources"])
    rows = []
    for ci, claim in enumerate(ann["claims"]):
        per_src = ann_row.get(claim["key"], {})
        cells = ""
        reason_rows = ""
        for si, src in enumerate(ann["sources"]):
            stance, reason = per_src.get(src, ("—", ""))
            style = STANCE_STYLE.get(stance, "background:#222233")
            if reason:
                rid = f"reason-{ci}-{si}"
                cells += (f'<td><span class="stance-badge clf-badge-click" '
                          f'style="{style};color:#fff" '
                          f'onclick="toggleReason(\'{rid}\')" '
                          f'title="Click to show the justification">{stance}</span></td>')
                reason_rows += (
                    f'<tr id="{rid}" class="clf-reason" hidden>'
                    f'<td colspan="{n_cols}">'
                    f'<span class="clf-reason-src">'
                    f'{esc(labels[src])} · {esc(claim["label"])} → {stance}</span>'
                    f'{esc(reason)}</td></tr>')
            else:
                cells += (f'<td><span class="stance-badge" style="{style};color:#fff">'
                          f'{stance}</span></td>')
        rows.append(
            f'<tr title="{esc(claim["pro"])} / {esc(claim["con"])}">'
            f'<td>{esc(claim["label"])}</td>{cells}</tr>' + reason_rows)
    head = "".join(f"<th>{esc(labels[s])}</th>" for s in ann["sources"])
    return f"""<section>
      <h2>Classifications</h2>
      <div class="clf-hint">
        <span>Click a badge to read the source's justification.</span>
        <button data-open="0" onclick="toggleAllReasons(this)">show all</button>
      </div>
      <table class="clf-table">
        <thead><tr><th>Claim</th>{head}</tr></thead>
        <tbody>{"".join(rows)}</tbody>
      </table>
    </section>"""


def build_page(i: int, row, n_total: int, cluster_labels: dict,
               cluster_cols: list, ann: dict | None = None,
               ann_row: dict | None = None, paper_id: str = "",
               prev_page: str = "", next_page: str = "") -> str:
    """One paper's page.  ``ann`` is None with annotation off (or nothing
    loaded), and the page then carries no annotation markup, style or script."""
    title    = str(row.get("title", "")   or "").strip() or f"Paper {i}"
    authors  = str(row.get("authors", "") or "").strip()
    year     = str(row.get("year", "")    or "").strip()
    doi      = str(row.get("doi", "")     or "").strip()
    abstract = str(row.get("abstract", "") or "").strip()

    # ── cluster table ──
    c_rows = []
    for col, label in cluster_cols:
        if col not in row.index:
            continue
        raw = row[col]
        cid = int(raw) if pd.notna(raw) else -1
        color = cluster_to_color(cid)
        if cid < 0:
            cid_label = "Noise / unclustered"
            badge_cls = "badge noise"
        else:
            default = f"Cluster {cid}"
            raw_label = cluster_labels.get(col, {}).get(str(cid), default)
            # BERTopic columns: prefix with topic id
            if "topic" in col:
                cid_label = f"T{cid}: {raw_label}"
            else:
                cid_label = raw_label
            badge_cls = "badge"
        c_rows.append(
            f'<tr><td>{label}</td>'
            f'<td><span class="{badge_cls}" style="background:{color}">{cid_label}</span></td></tr>'
        )
    clusters_html = "\n".join(c_rows) if c_rows else '<tr><td colspan="2">No cluster data</td></tr>'

    ann_html = annotation_section(ann, ann_row or {}) if ann else ""
    page_css = PAGE_CSS + (ANN_CSS if ann else "")
    page_js = f"\n  <script>{ANN_JS}</script>" if ann else ""

    doi_link = (f'<a href="https://doi.org/{doi}" target="_blank">{doi}</a>'
                if doi else "—")
    abstract_html = (f"<p>{abstract}</p>"
                     if abstract else "<p><em>No abstract available.</em></p>")

    # Neighbour links are page filenames, not row numbers: the pages are named
    # for their paper, and a re-ingest may reorder them.
    prev_link = (f'<a href="{esc(prev_page)}">← previous</a>'
                 if prev_page else '<span class="disabled">←</span>')
    next_link = (f'<a href="{esc(next_page)}">next →</a>'
                 if next_page else '<span class="disabled">→</span>')
    id_line = (f'<p class="meta">ID: {esc(paper_id)}</p>' if paper_id else "")

    escaped_title = title.replace("<", "&lt;").replace(">", "&gt;")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escaped_title}</title>
  <style>{page_css}</style>
</head>
<body>
  <nav>
    {prev_link}
    <span class="counter">Paper {i + 1} of {n_total}</span>
    {next_link}
    <span class="spacer"></span>
    <a href="{BACK_LINK}">← Back to graph</a>
  </nav>
  <main>
    <h1>{escaped_title}</h1>
    <p class="meta">{authors}</p>
    <p class="meta">Year: {year}</p>
    {id_line}
    <p class="doi">DOI: {doi_link}</p>

    <section class="abstract">
      <h2>Abstract</h2>
      {abstract_html}
    </section>

    <section>
      <h2>Cluster assignments</h2>
      <table>{clusters_html}</table>
    </section>
    {ann_html}
  </main>{page_js}
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.parse_args()

    # Both inputs are stated refusals when absent, before anything is written.
    if not os.path.exists(CLUSTERS_FILE):
        corpus_config.fail(f"{CLUSTERS_FILE} not found — the pages list each "
                           "paper's clusters; run cluster_papers.py first")
    if not os.path.exists(CANONICAL_FILE):
        corpus_config.fail(f"{CANONICAL_FILE} not found — the pages carry its "
                           "abstracts; run csv2csv.py first")

    print("Loading data…")
    df = pd.read_csv(CLUSTERS_FILE, dtype={paper_identity.ID_COLUMN: str})

    # Identity first: it names the pages and drives the annotation join.
    df, how, problems = paper_identity.ensure_frame_identity(
        df, CFG, table=CLUSTERS_FILE)
    for problem in problems:
        print(f"  warning: {problem}")
    if how not in (None, "present"):
        print(f"  attached {paper_identity.ID_COLUMN} from {how}")

    # Page names come from the index, the same authority export_html.py builds
    # its links from, so a link and the file it points at cannot be derived from
    # two tables that disagree.
    paper_ids, page_files, page_problem = paper_identity.paper_pages(CFG)
    if page_problem:
        print(f"  warning: {page_problem} — falling back to positional page "
              "filenames; run migrate_identity.py to attach identifiers to the "
              "existing artifacts without recomputing anything")
    if len(page_files) != len(df):
        index_file = paper_identity.index_path(CFG) or "the index"
        corpus_config.fail(
            f"{CLUSTERS_FILE} has {len(df)} rows but {index_file} "
            f"names {len(page_files)} papers — they describe different corpora, "
            "so the pages cannot be named; re-run the pipeline from ingest")

    # The abstract comes from the canonical CSV (the cluster file lacks it),
    # joined on paper_id — never paired by position, which would put one
    # paper's abstract on another's page the moment the two tables disagree.
    ID = paper_identity.ID_COLUMN
    df_base = pd.read_csv(CANONICAL_FILE, dtype=str).fillna("")
    if ID not in df_base.columns or ID not in df.columns:
        where = CANONICAL_FILE if ID not in df_base.columns else CLUSTERS_FILE
        corpus_config.fail(f"{where} carries no {ID} column, so the abstracts "
                           "cannot be joined to the papers — run "
                           "migrate_identity.py")
    if "abstract" in df_base.columns:
        by_id = dict(zip(df_base[ID].str.strip(), df_base["abstract"]))
        df["abstract"] = [by_id.get(str(pid or "").strip(), "") for pid in df[ID]]

    # Annotation is asked about before anything of it is touched: off, no
    # source is opened and no page carries any of it.
    annotation_on = annotation.enabled(CFG)
    ann, ann_by_id = None, {}
    if annotation_on:
        print("Loading annotation sources…")
        sources = annotation.load_sources(CFG, paper_ids)
        if sources:
            ann = {"claims": annotation.claims(CFG),
                   "sources": [src.name for src in sources],
                   "labels": {src.name: src.label for src in sources}}
            for src in sources:
                for pid, per_claim in src.data.items():
                    for claim, value in per_claim.items():
                        ann_by_id.setdefault(pid, {}).setdefault(claim, {})[src.name] = value
            print(f"  annotation: {len(ann_by_id)} papers, sources {ann['sources']}")
        else:
            print("  No annotation source yielded a stance — pages carry no "
                  "classification section.")
    # Which cluster columns a page lists, and their labels, come from the
    # registry: enabled spaces only, the stance column only with annotation
    # on, and every topic column with the label file it was written beside.
    methods = analysis_record.shown(CFG)
    cluster_cols = [(m.column, m.label) for m in methods]

    # Load topic labels for cluster badge text
    cluster_labels: dict[str, dict] = {}
    for m in methods:
        if m.labels_key is None:
            continue
        fname = CFG.artifact(m.labels_key)
        if os.path.exists(fname):
            with open(fname, encoding="utf-8") as f:
                cluster_labels[m.column] = json.load(f)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    n = len(df)

    for i, row in df.iterrows():
        html = build_page(i, row, n, cluster_labels, cluster_cols,
                          ann=ann, ann_row=ann_by_id.get(paper_ids[i], {}),
                          paper_id=paper_ids[i],
                          prev_page=page_files[i - 1] if i > 0 else "",
                          next_page=page_files[i + 1] if i < n - 1 else "")
        with open(os.path.join(OUTPUT_DIR, page_files[i]), "w", encoding="utf-8") as f:
            f.write(html)

    # Retire pages this run did not write — the positional {row}.html pages of
    # any earlier run among them, so no stale page is left to be linked to.
    #
    # Two guards. Nothing is swept when this run wrote nothing: an empty or
    # truncated cluster table would otherwise delete the whole directory and
    # still exit 0. And only names this exporter could itself have produced are
    # candidates, so a corpus whose pages live in its output directory keeps its
    # graph and viewer entry.
    written = set(page_files)
    if written:
        stale = sorted(name for name in os.listdir(OUTPUT_DIR)
                       if name not in written and _is_exporter_page(name))
        for name in stale:
            os.remove(os.path.join(OUTPUT_DIR, name))
        if stale:
            positional = sum(1 for name in stale if re.fullmatch(r"\d+\.html", name))
            print(f"Removed {len(stale)} superseded page(s) from {OUTPUT_DIR}/ "
                  f"({positional} positional)")

    print(f"Written {n} pages → {OUTPUT_DIR}/")
    if n:
        print(f"Open {os.path.join(OUTPUT_DIR, page_files[0])} "
              f"or link from {CFG.artifact('graph_html')}")


if __name__ == "__main__":
    main()

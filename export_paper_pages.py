"""
Generate one HTML page per paper in the configured per-paper-page directory.

Pages are named for the paper's identifier — papers/{paper_id}.html — so a
paper's URL survives a re-ingest that moves its row.  Filenames are sanitised
for filesystem safety and derived only from the identifier, never from row
order.  Any page in the directory that this run did not write is removed,
which is what retires the positional `{row}.html` pages of earlier runs.

External classifications are joined by identifier too; records naming a paper
this corpus does not contain are counted and reported rather than dropped in
silence.

Inputs, the output directory and the link back to the viewer all come from the
corpus configuration (see corpus_config.py).

Usage:
    uv run python3 export_paper_pages.py
    uv run python3 export_paper_pages.py --config other_corpus.toml
"""
import argparse
import colorsys
import json
import os
import re
import pandas as pd

import corpus_config
import paper_identity

CFG = corpus_config.load_or_exit()

CLUSTERS_FILE        = CFG.artifact("clusters")
CANONICAL_FILE       = CFG.artifact("canonical")
THESES_FILE          = CFG.artifact("annotations")
TOPIC_LABELS_FILE    = CFG.artifact("topic_labels")
TOPIC_LABELS_FT_FILE = CFG.artifact("topic_labels_ft")
OUTPUT_DIR           = CFG.artifact("paper_pages_dir")
# Artifacts that live alongside the pages and are emphatically not pages.  The
# stale sweep must never touch them, which matters when a corpus points
# paper_pages_dir at its output directory.
NOT_A_PAGE = {os.path.basename(CFG.artifact("graph_html")),
              os.path.basename(CFG.artifact("viewer_entry"))}

# Display names for the classification sources, and the link back to the
# viewer — the same configuration keys export_html.py resolves, so the two
# exports cannot disagree about where the pages live or where "back" goes.
CLF_SOURCE_LABELS = {src["name"]: src["label"] for src in CFG.annotation_sources()}
BACK_LINK = os.path.relpath(CFG.artifact("viewer_entry"),
                            os.path.abspath(OUTPUT_DIR)).replace(os.sep, "/")

CLF_THESIS_IDS = ["1", "2", "3", "4", "5"]

CLUSTER_COLS = [
    ("cluster_embeddings",           "Embeddings (HDBSCAN)"),
    ("cluster_keywords",             "Keywords (HDBSCAN)"),
    ("cluster_stance",               "Stance (HDBSCAN)"),
    ("cluster_louvain_embeddings",   "Louvain / embeddings"),
    ("cluster_louvain_keywords",     "Louvain / keywords"),
    ("cluster_topic",                "BERTopic"),
    ("cluster_embeddings_ft",        "Embeddings FT (HDBSCAN)"),
    ("cluster_louvain_embeddings_ft","Louvain / embeddings FT"),
    ("cluster_topic_ft",             "BERTopic (fine-tuned)"),
]

THESIS_KEYS = [
    ("current_possibility",         "AI is currently conscious"),
    ("future_possibility",          "AI could be conscious in future"),
    ("functionalism",               "Functionalism"),
    ("computational_functionalism", "Computational functionalism"),
    ("biology",                     "Biology required for consciousness"),
]

STANCE_STYLE = {
    "supports": ("background:#44dd88;border-color:#22bb66", "supports"),
    "opposes":  ("background:#ff4455;border-color:#cc2233", "opposes"),
    "neutral":  ("background:#333348;border-color:#444460", "neutral"),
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
    .stance-badge {
      display: inline-block; padding: 2px 11px; border-radius: 12px;
      font-size: 0.77rem; font-weight: 500; color: #fff;
      border: 1px solid transparent;
    }
    .noise { background: #333345 !important; color: #8888aa !important; }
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

PAGE_JS = """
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


CLF_BADGE_STYLE = {
    "positive": "background:#44dd88;border-color:#22bb66",
    "negative": "background:#ff4455;border-color:#cc2233",
    "neutral":  "background:#333348;border-color:#444460",
}


def iter_clf_records(path: str):
    """Yield (paper_key, thesis_id, classification, reason, pos_label, neg_label).
    Two formats are supported:
      * JSON array (Claude/Gemini): one record per paper × thesis, with
        paper_key / thesis_id / classification / reason / thesis_positive / thesis_negative
      * JSONL (Fable): one line per paper, {"id": key, "theses": {tid: {"output", "justification"}}};
        thesis labels are not in the file, so they come from theses.py.
    """
    if path.endswith(".jsonl"):
        try:
            from theses import THESIS_PAIRS
        except ImportError:
            THESIS_PAIRS = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = rec.get("id") or rec.get("paper_key")
                for tid, val in (rec.get("theses") or {}).items():
                    clf = val.get("output") if isinstance(val, dict) else val
                    if not clf:
                        continue
                    reason = val.get("justification", "") if isinstance(val, dict) else ""
                    pair = (THESIS_PAIRS[int(tid) - 1]
                            if 0 < int(tid) <= len(THESIS_PAIRS) else None)
                    yield (key, str(tid), clf, reason,
                           pair["pro"] if pair else "", pair["con"] if pair else "")
        return

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    for r in raw:
        yield (r["paper_key"], str(r["thesis_id"]), r["classification"],
               r.get("reason", ""), r["thesis_positive"], r["thesis_negative"])


def load_clf_data(paper_ids):
    """Return (clf_by_id, thesis_labels, sources) from LLM classification files.
    clf_by_id:     {paper_id: {thesis_id_str: {source: (classification, reason)}}}
    thesis_labels: {thesis_id_str: {"pos": ..., "neg": ...}}
    sources:       list of available source names

    The join is on the paper's identifier, which is what these files carry as
    `paper_key` / `id`. Records naming an identifier this corpus does not hold
    are counted and reported; they cannot silently land on another paper.
    """
    available = {src["name"]: src["path"] for src in CFG.annotation_sources()}
    if not available:
        return {}, {}, []

    known = {pid for pid in paper_ids if pid}
    if not known:
        print("  No paper identifiers available — LLM classifications omitted.")
        return {}, {}, []

    unmatched = paper_identity.UnmatchedAnnotations()
    clf_by_id = {}
    thesis_labels = {}
    for source, path in available.items():
        for key, tid, clf, reason, pos, neg in iter_clf_records(path):
            paper_id = str(key or "").strip()
            if paper_id not in known:
                unmatched.record(source, paper_id)
                continue
            clf_by_id.setdefault(paper_id, {}).setdefault(tid, {})[source] = (clf, reason)
            if tid not in thesis_labels and pos:
                thesis_labels[tid] = {"pos": pos, "neg": neg}

    if unmatched.total:
        print(f"  {unmatched.total} classification(s) name an identifier absent "
              "from this corpus — skipped:")
        unmatched.report()
    return clf_by_id, thesis_labels, list(available.keys())


def build_page(i: int, row, thesis_row, n_total: int, cluster_labels: dict,
               clf_row: dict, thesis_labels: dict, clf_sources: list,
               paper_id: str = "", prev_page: str = "", next_page: str = "") -> str:
    title    = str(row.get("title", "")   or "").strip() or f"Paper {i}"
    authors  = str(row.get("authors", "") or "").strip()
    year     = str(row.get("year", "")    or "").strip()
    doi      = str(row.get("doi", "")     or "").strip()
    # Abstract: prefer the canonical corpus CSV, fall back to the theses row
    abstract = str(row.get("abstract", "") or "").strip()
    if not abstract:
        abstract = str((thesis_row or {}).get("abstract", "") or "").strip()

    # ── cluster table ──
    c_rows = []
    for col, label in CLUSTER_COLS:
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

    # ── LLM classification table (one column per source) ──
    clf_rows = []
    n_cols = 1 + len(clf_sources)
    for tid in sorted(thesis_labels.keys(), key=int):
        labels  = thesis_labels[tid]
        per_src = clf_row.get(tid, {})
        cells   = ""
        reason_rows = ""
        for src in clf_sources:
            clf, reason = per_src.get(src, ("—", ""))
            style = CLF_BADGE_STYLE.get(clf, "background:#222233")
            if reason:
                # Badge toggles a full-width row with the model's justification.
                rid = f"reason-{tid}-{src}"
                cells += (f'<td><span class="stance-badge clf-badge-click" '
                          f'style="{style};color:#fff" '
                          f'onclick="toggleReason(\'{rid}\')" '
                          f'title="Click to show the justification">{clf}</span></td>')
                reason_rows += (
                    f'<tr id="{rid}" class="clf-reason" hidden>'
                    f'<td colspan="{n_cols}">'
                    f'<span class="clf-reason-src">'
                    f'{CLF_SOURCE_LABELS.get(src, src.title())} · T{tid} → {clf}</span>'
                    f'{esc(reason)}</td></tr>')
            else:
                cells += (f'<td><span class="stance-badge" style="{style};color:#fff">'
                          f'{clf}</span></td>')
        pos_esc = esc(labels["pos"])
        neg_esc = esc(labels["neg"])
        clf_rows.append(
            f'<tr title="{pos_esc} / {neg_esc}"><td>T{tid}: {pos_esc}</td>{cells}</tr>'
            + reason_rows
        )
    clf_html = "\n".join(clf_rows) if clf_rows else ""
    clf_head = "".join(f"<th>{CLF_SOURCE_LABELS.get(s, s.title())}</th>" for s in clf_sources)

    # ── stance table ──
    s_rows = []
    if thesis_row:
        for key, label in THESIS_KEYS:
            stance = str(thesis_row.get(f"{key}__stance", "") or "").strip()
            score  = thesis_row.get(f"{key}__score", "")
            if not stance:
                continue
            style, _ = STANCE_STYLE.get(stance, STANCE_STYLE["neutral"])
            try:
                score_str = f" ({float(score):.2f})" if score and float(score) != 0 else ""
            except (ValueError, TypeError):
                score_str = ""
            s_rows.append(
                f'<tr><td>{label}</td>'
                f'<td><span class="stance-badge" style="{style};color:#fff">'
                f'{stance}{score_str}</span></td></tr>'
            )
    stances_html = "\n".join(s_rows) if s_rows else '<tr><td colspan="2">No stance data</td></tr>'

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
  <style>{PAGE_CSS}</style>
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
    {f'''<section>
      <h2>Classifications (LLM)</h2>
      <div class="clf-hint">
        <span>Click a badge to read the model's justification.</span>
        <button data-open="0" onclick="toggleAllReasons(this)">show all</button>
      </div>
      <table class="clf-table">
        <thead><tr><th>Thesis</th>{clf_head}</tr></thead>
        <tbody>{clf_html}</tbody>
      </table>
    </section>''' if clf_html else ''}
    {f'''<section>
      <h2>Thesis stances (NLI)</h2>
      <table>{stances_html}</table>
    </section>''' if s_rows else ''}
  </main>
  <script>{PAGE_JS}</script>
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.parse_args()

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
        corpus_config.fail(
            f"{CLUSTERS_FILE} has {len(df)} rows but {CFG.artifact('index')} "
            f"names {len(page_files)} papers — they describe different corpora, "
            "so the pages cannot be named; re-run the pipeline from ingest")

    # Merge the abstract in from the canonical CSV (the cluster file lacks it)
    if os.path.exists(CANONICAL_FILE):
        df_base = pd.read_csv(CANONICAL_FILE, dtype=str).fillna("")
        if "abstract" in df_base.columns and len(df_base) == len(df):
            df["abstract"] = df_base["abstract"].values
    df_theses = pd.read_csv(THESES_FILE).fillna("") if os.path.exists(THESES_FILE) else None
    clf_by_id, thesis_labels, clf_sources = load_clf_data(paper_ids)
    print(f"  LLM clf data: {len(clf_by_id)} papers, sources: {clf_sources}")

    # Load topic labels for cluster badge text
    cluster_labels: dict[str, dict] = {}
    for col, fname in [("cluster_topic", TOPIC_LABELS_FILE),
                       ("cluster_topic_ft", TOPIC_LABELS_FT_FILE)]:
        if os.path.exists(fname):
            with open(fname, encoding="utf-8") as f:
                cluster_labels[col] = json.load(f)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    n = len(df)

    for i, row in df.iterrows():
        thesis_row = (df_theses.iloc[i].to_dict()
                      if df_theses is not None and i < len(df_theses) else None)
        clf_row = clf_by_id.get(paper_ids[i], {})
        html = build_page(i, row, thesis_row, n, cluster_labels, clf_row,
                          thesis_labels, clf_sources,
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

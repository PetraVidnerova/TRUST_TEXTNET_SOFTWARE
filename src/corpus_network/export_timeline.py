"""
Generate a standalone timeline HTML chart showing, for each configured claim,
the number of papers per year that support / oppose / are neutral on it,
according to one annotation source.

Part of the optional annotation plugin (see annotation.py).  With
``[annotation].enabled = false`` — the default — this stage says so and exits 0
without opening any file.

The source is chosen with ``--source NAME``: ``nli`` (the classify_theses.py
table) or the name of any ``[[annotation.sources]]`` entry.  By default the NLI
table is used when it exists, otherwise the first configured source that does.
Papers the source has not classified on a claim are not counted for it; the
subtitle says how many were.

Usage:
    uv run python3 -m corpus_network.export_timeline --config my_corpus.toml
    uv run python3 -m corpus_network.export_timeline --config my_corpus.toml --source reviewer
"""
import argparse
import csv
import html as html_lib
import json
import os
from collections import defaultdict

from corpus_network import annotation
from corpus_network import corpus_config

CFG = corpus_config.load_or_exit()

CANONICAL_FILE = CFG.artifact("canonical")
OUTPUT_FILE    = CFG.artifact("timeline_html")


def esc(text) -> str:
    return html_lib.escape(str(text))


def paper_years() -> tuple[list[str], dict[str, int]]:
    """Every paper_id, and paper_id → publication year for the dated ones,
    from the canonical corpus table."""
    ids, years = [], {}
    with open(CANONICAL_FILE, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pid = str(row.get(annotation.ID_COLUMN) or "").strip()
            year = str(row.get("year") or "").strip()
            if year.endswith(".0"):              # pandas round-trips years as floats
                year = year[:-2]
            if pid:
                ids.append(pid)
                if year.isdigit():
                    years[pid] = int(year)
    return ids, years


def build_chart_data(source, claims, years_by_id):
    years = sorted(set(years_by_id.values()))
    charts = []
    for claim in claims:
        key = claim["key"]
        counts = defaultdict(lambda: {s: 0 for s in annotation.STANCES})
        for paper_id, per_claim in source.data.items():
            year = years_by_id.get(paper_id)
            if year is None or key not in per_claim:
                continue
            counts[year][per_claim[key][0]] += 1
        charts.append({
            "key": key,
            "label": claim["label"],
            "pro": claim["pro"],
            "con": claim["con"],
            "years": years,
            **{s: [counts[y][s] for y in years] for s in annotation.STANCES},
        })
    return charts


def render_html(charts, title, subtitle):
    charts_json = json.dumps(charts, indent=2).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{esc(title)}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4/dist/chart.umd.min.js"></script>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", system-ui, sans-serif;
    background: #0e1117;
    color: #e0e0e0;
    padding: 2rem 3rem 3rem;
  }}
  h2 {{
    font-size: 1.3rem;
    font-weight: 600;
    color: #ffffff;
    margin-bottom: 0.4rem;
  }}
  .subtitle {{
    font-size: 0.88rem;
    color: #9090a0;
    margin-bottom: 2rem;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 2rem;
  }}
  .card {{
    background: #13151f;
    border: 1px solid #2a2a3a;
    border-radius: 8px;
    padding: 1.2rem 1.4rem 1rem;
  }}
  .card:last-child:nth-child(odd) {{
    grid-column: 1 / -1;
    max-width: 50%;
    justify-self: center;
  }}
  .card-title {{
    font-size: 0.9rem;
    font-weight: 600;
    color: #c8c8d8;
    margin-bottom: 0.8rem;
    text-align: center;
  }}
  canvas {{ width: 100% !important; }}
</style>
</head>
<body>

<h2>{esc(title)}</h2>
<p class="subtitle">
  {subtitle}
</p>

<div class="grid" id="grid"></div>

<script>
const CHARTS = {charts_json};

const COLORS = {{
  supports: {{ fill: "rgba(70,180,130,0.75)",  border: "rgba(70,180,130,1)"  }},
  opposes:  {{ fill: "rgba(220,80,80,0.75)",   border: "rgba(220,80,80,1)"   }},
  neutral:  {{ fill: "rgba(120,120,150,0.55)", border: "rgba(120,120,150,1)" }},
}};

const LABELS = {{
  supports: "supports",
  opposes:  "opposes",
  neutral:  "neutral",
}};

const grid = document.getElementById("grid");

CHARTS.forEach(c => {{
  const card = document.createElement("div");
  card.className = "card";
  const head = document.createElement("div");
  head.className = "card-title";
  head.textContent = c.label;
  head.title = c.pro + " / " + c.con;
  const canvas = document.createElement("canvas");
  canvas.id = "chart-" + c.key;
  card.appendChild(head);
  card.appendChild(canvas);
  grid.appendChild(card);

  const ctx = document.getElementById("chart-" + c.key).getContext("2d");
  new Chart(ctx, {{
    type: "bar",
    data: {{
      labels: c.years,
      datasets: ["supports","opposes","neutral"].map(s => ({{
        label: LABELS[s],
        data: c[s],
        backgroundColor: COLORS[s].fill,
        borderColor: COLORS[s].border,
        borderWidth: 1,
      }})),
    }},
    options: {{
      responsive: true,
      plugins: {{
        legend: {{
          position: "bottom",
          labels: {{ color: "#9090a0", boxWidth: 12, padding: 10, font: {{ size: 11 }} }},
        }},
        tooltip: {{ mode: "index", intersect: false }},
      }},
      scales: {{
        x: {{
          stacked: true,
          ticks: {{ color: "#9090a0", maxRotation: 45, font: {{ size: 10 }} }},
          grid: {{ color: "#1e2030" }},
        }},
        y: {{
          stacked: true,
          ticks: {{ color: "#9090a0", stepSize: 1, font: {{ size: 10 }} }},
          grid: {{ color: "#1e2030" }},
          title: {{ display: false }},
        }},
      }},
    }},
  }});
}});
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.add_argument("--source", metavar="NAME", default=None,
                        help="annotation source to chart: 'nli' or a "
                             "[[annotation.sources]] name (default: nli when "
                             "present, else the first available source)")
    parser.add_argument("--output", default=OUTPUT_FILE,
                        help=f"output HTML file (default: {OUTPUT_FILE})")
    args = parser.parse_args()

    if not annotation.enabled(CFG):
        print(f"export_timeline.py: {annotation.off_reason()}.")
        return

    specs = annotation.source_specs(CFG)
    names = [s["name"] for s in specs]
    if args.source is not None and args.source not in names:
        corpus_config.fail(f"--source {args.source!r} is not a configured "
                           f"annotation source (known: {', '.join(names)})")
    if not os.path.exists(CANONICAL_FILE):
        corpus_config.fail(f"{CANONICAL_FILE} not found — run csv2csv.py first")

    paper_ids, years_by_id = paper_years()
    wanted = [args.source] if args.source else [
        s["name"] for s in specs if os.path.exists(s["path"])][:1]
    if not wanted:
        print("export_timeline.py: annotation is on but no source is available "
              "yet — run classify_theses.py or add a [[annotation.sources]] "
              "file; no timeline written.")
        return

    print("Loading annotation source…")
    loaded = annotation.load_sources(CFG, paper_ids, only=wanted)
    if not loaded:
        corpus_config.fail(f"annotation source {wanted[0]!r} yielded no usable "
                           "stance — see above")
    source = loaded[0]
    claims = annotation.claims(CFG)

    charts = build_chart_data(source, claims, years_by_id)
    title = f"{CFG.name} – Claim Timelines ({source.label})"
    subtitle = (f"Number of papers per year taking each stance on each claim "
                f"(supports&thinsp;/&thinsp;opposes&thinsp;/&thinsp;neutral), "
                f"according to {esc(source.label)}: {len(source.data)} of "
                f"{len(paper_ids)} papers classified, {len(years_by_id)} dated.")
    CFG.ensure_output_dir()
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(render_html(charts, title, subtitle))
    n_years = len(charts[0]["years"]) if charts else 0
    print(f"Written {args.output}  ({len(charts)} charts, data over {n_years} "
          f"years, source {source.name})")


if __name__ == "__main__":
    main()

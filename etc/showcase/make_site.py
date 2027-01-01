#!/usr/bin/env python3
"""the showcase's static site (GitHub Pages) from run_cases.py's outputs: the current cases (the
latest branch's), each release's, and per metric its values over the releases

    python3 etc/showcase/make_site.py --current bin/showcase/current \\
        --releases bin/showcase/releases --site bin/showcase/site --repo plamn

--releases: a directory per release, named by its tag, holding run_cases.py's output for it and
a release.json ({"tag", "date", "commit"}); the releases ordered by date. The site:

    index.html              the current cases by category, a card each
    cases/<case>.html       a current case's page: status, metrics, plots, its trend
    current/<case>/         their plots and case.json
    trends.html             every case's trend
    style.css               static/style.css
    releases/index.html     the releases and their cases' statuses
    releases/<tag>/         a release's page, plots and case.json's
    history.json            {case: {metric: [{tag, date, value, expected, pass}, ...]}}
    trends/<case>.png       a case's metrics over the releases (a panel a metric)

Plain HTML and PNGs: no scripts, nothing fetched from elsewhere.
"""

import argparse
import html
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def page(repo, title, content, nav, aside, depth=0):
    """a page: the top bar (nav: the active section), the left column, the content; depth: its
    directories under the site's root"""
    up = "../" * depth
    sections = (("current", "index.html", "Current"), ("releases", "releases/index.html",
                "Releases"), ("trends", "trends.html", "Trends"))
    links = "".join(link(f"{up}{href}", label, key == nav) for key, href, label in sections)
    return (f"<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{html.escape(title)}</title>"
            f"<link rel=\"stylesheet\" href=\"{up}style.css\"></head><body>"
            f"<header class=\"top\"><a class=\"brand\" href=\"{up}index.html\">"
            f"{html.escape(repo)} showcase</a><nav>{links}</nav></header>"
            f"<div class=\"docs\"><aside>{aside(up)}</aside><main>{content}</main></div>"
            "</body></html>\n")


def categories(records):
    """records by their category, in first seen order, each's sorted by title"""
    out = {}
    for r in records:
        out.setdefault(r.get("category", "other"), []).append(r)
    return {c: sorted(rs, key=lambda r: r["title"]) for c, rs in out.items()}


def left_column(current, releases, active):
    """the aside: the current cases by category, the releases, the trends; active: the page's
    key (a case's name, a release's tag, "trends" or "index")"""

    def aside(up):
        parts = ["<h4>Cases</h4>",
                 link(f"{up}index.html", "Overview", active == "index")]
        for category, records in categories(current).items():
            parts.append(f"<div class=\"group\">{html.escape(category)}</div>")
            parts += [link(f"{up}cases/{r['name']}.html", r["title"], active == r["name"])
                      for r in records]
        parts.append("<h4>Releases</h4>")
        parts += [link(f"{up}releases/{rel['tag']}/index.html", rel["tag"],
                       active == rel["tag"]) for rel in reversed(releases)]
        if not releases:
            parts.append("<span class=\"muted\">none yet</span>")
        parts += ["<h4>Trends</h4>", link(f"{up}trends.html", "Over the releases",
                                          active == "trends")]
        return "".join(parts)

    return aside


def link(href, label, active):
    marked = ' class="active"' if active else ""
    return f"<a href=\"{html.escape(href)}\"{marked}>{html.escape(label)}</a>"


def cases_in(directory):
    if not directory or not Path(directory).is_dir():
        return []
    records = [json.loads(p.read_text()) for p in sorted(Path(directory).glob("*/case.json"))]
    return sorted(records, key=lambda r: r["name"])


def number(v):
    return f"{v:.6g}" if isinstance(v, float) else html.escape(str(v))


def status(s):
    return f"<span class=\"badge {s}\">{s}</span>"


def metrics_table(metrics):
    rows = []
    for name, m in metrics.items():
        tol = (f"rtol {m['rtol']:g}" if "rtol" in m else f"atol {m['atol']:g}"
               if "atol" in m else "")
        check = "" if m.get("pass") is None else status("pass" if m["pass"] else "fail")
        rows.append(f"<tr><td>{html.escape(name)}</td><td class=\"num\">{number(m['value'])}"
                    f"</td><td class=\"num\">{number(m.get('expected', ''))}</td>"
                    f"<td>{tol}</td><td>{html.escape(m.get('unit', ''))}</td><td>{check}</td></tr>")
    head = "<tr><th>metric</th><th>value</th><th>expected</th><th>tolerance</th><th>unit</th>" \
           "<th></th></tr>"
    return f"<table>{head}{''.join(rows)}</table>" if rows else ""


def case_section(record, prefix, trend=None, heading="h2"):
    r = record
    parts = [f"<{heading} id=\"{r['name']}\">{html.escape(r['title'])} {status(r['status'])}"
             f"</{heading}>",
             f"<p class=\"lead\">{html.escape(r['summary'])}</p>",
             f"<p class=\"muted\"><span class=\"tag\">{html.escape(r.get('category', 'other'))}"
             f"</span> commit <code>{html.escape(r.get('commit', '')[:10])}</code>, "
             f"{r['seconds']} s</p>"]
    if r.get("error"):
        parts.append(f"<pre>{html.escape(r['error'])}</pre>")
    parts.append(metrics_table(r["metrics"]))
    for plot in r["plots"]:
        src = f"{prefix}{r['name']}/{plot['file']}"
        parts.append(f"<figure><img src=\"{html.escape(src)}\" alt=\"{html.escape(plot['caption'])}"
                     f"\"><figcaption>{html.escape(plot['caption'])}</figcaption></figure>")
    if trend:
        parts.append(f"<figure><img src=\"{trend}\" alt=\"metrics over the releases\">"
                     "<figcaption>Its metrics over the releases.</figcaption></figure>")
    return "".join(parts)


def card(record, href):
    r = record
    return (f"<a class=\"card\" href=\"{html.escape(href)}\"><header><h3>"
            f"{html.escape(r['title'])}</h3>{status(r['status'])}</header>"
            f"<p>{html.escape(r['summary'])}</p></a>")


def copy_cases(src, dst):
    for record in cases_in(src):
        shutil.copytree(Path(src) / record["name"], Path(dst) / record["name"],
                        dirs_exist_ok=True)


def releases_in(directory):
    out = []
    for d in sorted(Path(directory).iterdir()) if directory and Path(directory).is_dir() else []:
        info_file = d / "release.json"
        info = json.loads(info_file.read_text()) if info_file.exists() else {}
        out.append({"tag": info.get("tag", d.name), "date": info.get("date", ""),
                    "commit": info.get("commit", ""), "dir": d, "cases": cases_in(d)})
    return sorted(out, key=lambda r: (r["date"], r["tag"]))


def history_of(releases):
    history = {}
    for rel in releases:
        for record in rel["cases"]:
            for name, m in record["metrics"].items():
                if isinstance(m["value"], (int, float)):
                    history.setdefault(record["name"], {}).setdefault(name, []).append(
                        {"tag": rel["tag"], "date": rel["date"], "value": m["value"],
                         "expected": m.get("expected"), "pass": m.get("pass")})
    return history


def trend_plots(history, site):
    if not history:
        return {}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (site / "trends").mkdir(parents=True, exist_ok=True)
    out = {}
    for case, metrics in history.items():
        fig, axes = plt.subplots(len(metrics), 1, figsize=(7, 2.2 * len(metrics)), squeeze=False,
                                 constrained_layout=True)
        for ax, (name, points) in zip(axes[:, 0], metrics.items()):
            tags = [p["tag"] for p in points]
            ax.plot(range(len(points)), [p["value"] for p in points], color="#257de0",
                    linewidth=2, marker="o", markersize=5)
            expected = [p["expected"] for p in points]
            if any(e is not None for e in expected):
                ax.plot(range(len(points)), expected, color="#666666", linestyle="--",
                        linewidth=1)
            ax.set_xticks(range(len(points)), tags, rotation=30, ha="right")
            ax.set_ylabel(name)
            ax.grid(alpha=0.3)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        fig.savefig(site / "trends" / f"{case}.png", dpi=110)
        plt.close(fig)
        out[case] = f"trends/{case}.png"
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--releases", type=Path, default=None)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--repo", default="damn")
    a = parser.parse_args(argv)

    if a.site.exists():
        shutil.rmtree(a.site)
    a.site.mkdir(parents=True)
    current = cases_in(a.current)
    copy_cases(a.current, a.site / "current")
    releases = releases_in(a.releases)
    history = history_of(releases)
    (a.site / "history.json").write_text(json.dumps(history, indent=1) + "\n")
    trends = trend_plots(history, a.site)

    shutil.copy(HERE / "static/style.css", a.site / "style.css")

    overview = [f"<h1>{html.escape(a.repo)} showcase</h1><p class=\"lead\">The cases as the "
                "latest branch runs them, rebuilt on every merge to it. Each release's are kept "
                "under <a href=\"releases/index.html\">Releases</a>, their metrics over the "
                "releases under <a href=\"trends.html\">Trends</a>.</p>"]
    for category, records in categories(current).items():
        overview.append(f"<h2>{html.escape(category)}</h2><div class=\"cards\">"
                        + "".join(card(r, f"cases/{r['name']}.html") for r in records)
                        + "</div>")
    (a.site / "index.html").write_text(
        page(a.repo, f"{a.repo} showcase", "".join(overview), "current", left_column(current, releases, "index")))

    (a.site / "cases").mkdir()
    for r in current:
        trend = f"../{trends[r['name']]}" if r["name"] in trends else None
        (a.site / "cases" / f"{r['name']}.html").write_text(
            page(a.repo, f"{r['title']} - {a.repo}", case_section(r, "../current/", trend, "h1"),
                 "current", left_column(current, releases, r["name"]), depth=1))

    rows = []
    for rel in reversed(releases):
        dst = a.site / "releases" / rel["tag"]
        copy_cases(rel["dir"], dst)
        content = (f"<h1>{html.escape(a.repo)} {html.escape(rel['tag'])}</h1><p class=\"muted\">"
                   f"{html.escape(rel['date'])}, commit <code>{html.escape(rel['commit'][:10])}"
                   f"</code></p>" + "".join(case_section(r, "") for r in rel["cases"]))
        (dst / "index.html").write_text(
            page(a.repo, f"{a.repo} {rel['tag']}", content, "releases", left_column(current, releases, rel["tag"]),
                 depth=2))
        cells = " ".join(f"<a href=\"{html.escape(rel['tag'])}/index.html#{r['name']}\">"
                         f"{html.escape(r['title'])}</a> {status(r['status'])}"
                         for r in rel["cases"])
        rows.append(f"<tr><td><a href=\"{html.escape(rel['tag'])}/index.html\">"
                    f"{html.escape(rel['tag'])}</a></td><td>{html.escape(rel['date'])}</td>"
                    f"<td>{cells}</td></tr>")
    table = (f"<table><tr><th>release</th><th>date</th><th>cases</th></tr>{''.join(rows)}"
             "</table>") if rows else "<p>No releases yet.</p>"
    (a.site / "releases").mkdir(exist_ok=True)
    (a.site / "releases" / "index.html").write_text(
        page(a.repo, f"{a.repo} releases", f"<h1>Releases</h1>{table}", "releases",
             left_column(current, releases, "releases"), depth=1))

    shown = [r for r in current if r["name"] in trends]
    content = ["<h1>Trends</h1><p class=\"lead\">Each case's metrics over the releases; the "
               "dashed line is the expected value.</p>"]
    content += [f"<h2 id=\"{r['name']}\">{html.escape(r['title'])}</h2><figure><img src=\""
                f"{trends[r['name']]}\" alt=\"{html.escape(r['title'])} over the releases\">"
                "</figure>" for r in shown]
    if not shown:
        content.append("<p>No releases yet.</p>")
    (a.site / "trends.html").write_text(
        page(a.repo, f"{a.repo} trends", "".join(content), "trends", left_column(current, releases, "trends")))
    (a.site / ".nojekyll").write_text("")
    print(f"{a.site}: {len(current)} current cases, {len(releases)} releases")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Sherlock Alias Graph Rendering

Writes the alias graph as JSON plus a standalone HTML force graph (d3 from cdnjs).
"""
from __future__ import annotations

import json
import os

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sherlock Alias Graph</title>
<style>
:root {
  --surface: #fcfcfb; --ink: #1f1f1d; --muted: #6b6b66; --line: #c9c8c2;
  --low: #86b6ef; --high: #0d366b; --alias: #1f1f1d; --tip: #ffffff;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --surface: #1a1a19; --ink: #ecebe7; --muted: #a3a29c; --line: #4a4a46;
    --low: #184f95; --high: #cde2fb; --alias: #ecebe7; --tip: #262624;
  }
}
:root[data-theme="dark"] {
  --surface: #1a1a19; --ink: #ecebe7; --muted: #a3a29c; --line: #4a4a46;
  --low: #184f95; --high: #cde2fb; --alias: #ecebe7; --tip: #262624;
}
body { margin: 0; padding: 16px; background: var(--surface); color: var(--ink);
       font: 14px/1.4 system-ui, sans-serif; }
h1 { font-size: 18px; margin: 0 0 4px; }
p.note { color: var(--muted); margin: 0 0 12px; }
#graph { width: 100%; height: 70vh; border: 1px solid var(--line); border-radius: 8px; }
#tip { position: fixed; pointer-events: none; background: var(--tip); color: var(--ink);
       border: 1px solid var(--line); border-radius: 6px; padding: 8px; max-width: 360px;
       font-size: 12px; white-space: pre-wrap; display: none; }
table { border-collapse: collapse; width: 100%; margin-top: 16px; font-size: 13px; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--line);
         overflow-wrap: anywhere; }
th { color: var(--muted); font-weight: 600; }
a { color: inherit; }
</style>
</head>
<body>
<h1>Alias graph</h1>
<p class="note">Node size and shade = relation score (darker/larger is stronger;
dashed ring = low-confidence site). Edge width = pair match probability. Hover for evidence.</p>
<svg id="graph" role="img" aria-label="Alias relationship graph"></svg>
<div id="tip"></div>
<table><thead><tr><th>Score</th><th>Site</th><th>URL</th><th>Aliases</th><th>Evidence</th></tr></thead>
<tbody id="rows"></tbody></table>
<script id="data" type="application/json">__DATA__</script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.8.5/d3.min.js"
  integrity="sha512-M7nHCiNUOwFt6Us3r8alutZLm9qMt4s9951uo8jqO4UwJ1hziseL6O3ndFyigx6+LREfZqnhHxYjKRJ8ZQ69DQ=="
  crossorigin="anonymous" referrerpolicy="no-referrer"></script>
<script>
const graph = JSON.parse(document.getElementById("data").textContent);
const css = getComputedStyle(document.documentElement);
const tone = d3.interpolateRgb(css.getPropertyValue("--low").trim(), css.getPropertyValue("--high").trim());
const evidenceOf = id => graph.edges.filter(e => e.source === id || e.target === id)
  .flatMap(e => e.evidence.map(x => `${x.kind} (${x.weight} bits): ${x.detail}`));

const rows = document.getElementById("rows");
graph.nodes.filter(n => n.type === "account").forEach(n => {
  const tr = rows.insertRow();
  const link = document.createElement("a");
  if (/^https?:/i.test(n.url)) link.href = n.url;
  link.textContent = n.url; link.rel = "noopener noreferrer";
  [n.score.toFixed(2), n.site + (n.low_confidence ? " (low confidence)" : ""), link,
   n.aliases.join(", "), evidenceOf(n.id).join("; ") || "-"].forEach(v => {
    const td = tr.insertCell();
    if (typeof v === "string") td.textContent = v; else td.appendChild(v);
  });
});

if (window.d3) {
  const svg = d3.select("#graph");
  const { width, height } = svg.node().getBoundingClientRect();
  const nodes = graph.nodes.map(n => ({ ...n }));
  const links = graph.edges.map(e => ({ ...e }));
  const radius = n => n.type === "alias" ? 12 : 5 + 14 * n.score;
  const sim = d3.forceSimulation(nodes)
    .force("link", d3.forceLink(links).id(n => n.id).distance(e => e.kind === "alias" ? 90 : 60))
    .force("charge", d3.forceManyBody().strength(-160))
    .force("center", d3.forceCenter(width / 2, height / 2))
    .force("collide", d3.forceCollide(n => radius(n) + 2));
  const edge = svg.append("g").selectAll("line").data(links).join("line")
    .attr("stroke", css.getPropertyValue("--line").trim())
    .attr("stroke-dasharray", e => e.kind === "alias" ? "3 3" : null)
    .attr("stroke-width", e => e.kind === "alias" ? 1 : 1 + 5 * e.weight);
  const node = svg.append("g").selectAll("circle").data(nodes).join("circle")
    .attr("r", radius)
    .attr("fill", n => n.type === "alias" ? css.getPropertyValue("--alias").trim() : tone(n.score))
    .attr("stroke", css.getPropertyValue("--surface").trim()).attr("stroke-width", 2)
    .attr("stroke-dasharray", n => n.low_confidence ? "2 2" : null)
    .call(d3.drag()
      .on("start", (ev, n) => { if (!ev.active) sim.alphaTarget(0.3).restart(); n.fx = n.x; n.fy = n.y; })
      .on("drag", (ev, n) => { n.fx = ev.x; n.fy = ev.y; })
      .on("end", (ev, n) => { if (!ev.active) sim.alphaTarget(0); n.fx = null; n.fy = null; }));
  node.filter(n => n.low_confidence).attr("stroke", css.getPropertyValue("--muted").trim());
  const label = svg.append("g").selectAll("text").data(nodes).join("text")
    .text(n => n.label).attr("font-size", 11).attr("fill", css.getPropertyValue("--ink").trim())
    .attr("dx", n => radius(n) + 3).attr("dy", 4);
  const tip = document.getElementById("tip");
  const show = (ev, text) => { tip.textContent = text; tip.style.display = "block";
    tip.style.left = (ev.clientX + 12) + "px"; tip.style.top = (ev.clientY + 12) + "px"; };
  const hide = () => { tip.style.display = "none"; };
  node.on("mousemove", (ev, n) => show(ev, n.type === "alias" ? `alias ${n.label}` :
      [`${n.site}  score ${n.score}`, n.url, `aliases: ${n.aliases.join(", ")}`,
       n.low_confidence ? "low-confidence site" : "", ...evidenceOf(n.id)].filter(Boolean).join("\\n")))
    .on("mouseleave", hide)
    .on("dblclick", (ev, n) => { if (/^https?:/i.test(n.url || "")) window.open(n.url, "_blank", "noopener"); });
  edge.on("mousemove", (ev, e) => e.evidence.length &&
      show(ev, e.evidence.map(x => `${x.kind} (${x.weight} bits): ${x.detail}`).join("\\n")))
    .on("mouseleave", hide);
  sim.on("tick", () => {
    edge.attr("x1", e => e.source.x).attr("y1", e => e.source.y)
        .attr("x2", e => e.target.x).attr("y2", e => e.target.y);
    node.attr("cx", n => n.x).attr("cy", n => n.y);
    label.attr("x", n => n.x).attr("y", n => n.y);
  });
}
</script>
</body>
</html>
"""


def render_html(graph: dict) -> str:
    """Embed the graph JSON safely (no '</script>' breakout) into the template."""
    data = json.dumps(graph).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return HTML_TEMPLATE.replace("__DATA__", data)


def json_path_for(html_path: str) -> str:
    return os.path.splitext(html_path)[0] + ".json"


def validate_output_path(html_path: str) -> None:
    """Fail fast (before scanning) on paths that would lose output."""
    if json_path_for(html_path) == html_path:
        raise ValueError(f"--graph path must not end in .json: {html_path}")
    directory = os.path.dirname(os.path.abspath(html_path))
    if not os.path.isdir(directory) or not os.access(directory, os.W_OK):
        raise ValueError(f"--graph directory does not exist or is not writable: {directory}")


def write_outputs(graph: dict, html_path: str) -> str:
    """Write html_path and a sibling .json; return the JSON path."""
    json_path = json_path_for(html_path)
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(graph, file, indent=2)
    with open(html_path, "w", encoding="utf-8") as file:
        file.write(render_html(graph))
    return json_path

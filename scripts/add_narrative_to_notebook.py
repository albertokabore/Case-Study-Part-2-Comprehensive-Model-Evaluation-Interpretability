"""Add author, introduction, observations between steps, and closing sections.

Markdown subtitles and short code guides appear immediately before their code cells.
Actual plots remain in executed outputs; no images are moved into editorial cells.

The text comes from scripts/narrative.py (numbers read from results.json), so the notebook and the
Word report carry identical wording. Re-running is safe: previously inserted cells (tagged with
metadata {"narrative": true}) are removed first. Markdown cells need no execution.

Run after executing the notebook:  python scripts/add_narrative_to_notebook.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import narrative as N  # noqa: E402
import research_design as D  # noqa: E402
from notebook_layout import code_heading  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks" / "Case_Study_Part2_Evaluation.ipynb"


def cell(text: str):
    c = nbf.v4.new_markdown_cell(text.strip())
    c.metadata["narrative"] = True
    return c


def bullets(items):
    return "\n".join(f"- {s}" for s in items)


def numbered(items):
    return "\n".join(f"{k}. {s}" for k, s in enumerate(items, 1))


def restore_plot_outputs(notebook):
    """Restore attachments when migrating a notebook from the older layout."""
    images = {}
    for c in notebook.cells:
        info = c.metadata.get("visualization")
        if not info:
            continue
        data = dict(info["other_data"])
        data["image/png"] = c.attachments["figure.png"]["image/png"]
        output = nbf.v4.new_output(info["output_type"], data=data,
                                   metadata=dict(info["output_metadata"]))
        images.setdefault(info["source_cell"], []).append((info["output_index"], output))
    for c in notebook.cells:
        for index, output in sorted(images.get(c.id, []), key=lambda pair: pair[0]):
            c.outputs.insert(index, output)


nb = nbf.read(NB, as_version=4)
restore_plot_outputs(nb)
cells = [c for c in nb.cells if not c.metadata.get("narrative")]

# Keep the author's requested wording visible before the long title/overview cell.
title = cells[0]
old_banner = title.metadata.get("author_banner", "")
if old_banner and title.source.startswith(old_banner + "\n\n"):
    title.source = title.source[len(old_banner) + 2:]
banner = f"**Author: {N.AUTHOR}**  \n**{N.AFFILIATION}**"
title.source = banner + "\n\n" + title.source
title.metadata["author_banner"] = banner

# 1) author + introduction right after the title cell
intro = cell("## Introduction\n\n" + f"**{N.AUTHOR}**  \n{N.AFFILIATION}  \nDecember 1, 2026\n\n"
             + "\n\n".join(N.INTRODUCTION) + "\n\n### Research objectives\n\n"
             + numbered(D.RESEARCH_OBJECTIVES))
out = [cells[0], intro]

# 2) observations for step k go immediately before the heading of section k+1
heading = re.compile(r"^## (\d)\. ")
for c in cells[1:]:
    if c.cell_type == "markdown":
        m = heading.match(c.source)
        if m and 2 <= int(m.group(1)) <= 8:
            k = int(m.group(1)) - 1
            if k == 1:
                out.append(cell("### Completing the collection requirement\n\n" + D.DATA_COLLECTION_PLAN))
            elif k == 4:
                out.append(cell("### Proposed live experiment (not conducted)\n\n"
                                + numbered(D.LIVE_EXPERIMENT_PLAN)))
            elif k == 5:
                out.append(cell(D.qualitative_markdown()))
            observations = cell("### Observations\n\n" + bullets(N.OBSERVATIONS[k]))
            observations.metadata["observations_step"] = k
            observations.metadata["observations_word_count"] = sum(len(s.split()) for s in N.OBSERVATIONS[k])
            out.append(observations)
    if c.cell_type == "code":
        out.append(code_heading(c))
    out.append(c)

# 3) closing sections
out.append(cell("### Assignment completion audit\n\n"
                "The eight-step summary is in `reports/results/assignment_requirement_audit.csv`; "
                "`reports/results/assignment_criterion_audit.csv` checks the individual requirements. "
                "The study does not complete a live experiment, participant fieldwork, a genuine product-content "
                "model, online business measurement, demographic fairness, or verified catastrophic-impact "
                "analysis. Designs and offline proxies are identified separately from completed research. "
                "The separate Research Project Rubric was not supplied."))
insights = cell("## Final insights\n\n" + bullets(N.FINAL_INSIGHTS))
insights.metadata["final_insights_word_count"] = sum(len(s.split()) for s in N.FINAL_INSIGHTS)
out.append(insights)
out.append(cell("## Recommendations\n\n" + numbered(N.RECOMMENDATIONS)))
out.append(cell("## Conclusion\n\n" + "\n\n".join(N.CONCLUSION)))

nb.cells = out
nbf.write(nb, NB)
n = sum(1 for c in out if c.metadata.get("narrative"))
print(f"inserted {n} narrative cells into {NB.name} ({len(out)} cells total)")
print(f"Observation sections between steps: {sum(bool(c.metadata.get('observations_step')) for c in out)}; "
      f"final insights: {insights.metadata['final_insights_word_count']} words; "
      f"code guides: {sum(bool(c.metadata.get('code_heading')) for c in out)}; "
      f"visualization subtitles: {sum(bool(c.metadata.get('code_heading', {}).get('figures')) for c in out)}")

"""Check execution, source consistency, numerical exports, and report packaging."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import re
import runpy
from unittest.mock import patch
import zipfile

from docx import Document
import nbformat
import numpy as np
import pandas as pd
from PIL import Image
from notebook_layout import figure_names

ROOT = Path(__file__).resolve().parents[1]
results = json.loads((ROOT / "reports/results/results.json").read_text())
notebook_path = ROOT / "notebooks/Case_Study_Part2_Evaluation.ipynb"
notebook = nbformat.read(notebook_path, as_version=4)
nbformat.validate(notebook)
code = [cell for cell in notebook.cells if cell.cell_type == "code"]
assert all(cell.execution_count is not None for cell in code), "Unexecuted code cell"
assert not [out for cell in code for out in cell.outputs if out.output_type == "error"]
assert len({cell.execution_count for cell in code}) == len(code), "Repeated execution counts"
intro = next(c for c in notebook.cells if c.cell_type == "markdown" and c.source.startswith("## Introduction"))
assert "Albert Kabore" in intro.source
affiliation = "PHD student in AI at the University of the Cumberlands"
assert affiliation in intro.source
assert notebook.cells[0].source.startswith("**Author: Albert Kabore**")
assert affiliation in notebook.cells[0].source
observations = [(i, c) for i, c in enumerate(notebook.cells) if c.metadata.get("observations_step")]
assert len(observations) == 7
assert {c.metadata["observations_step"] for _, c in observations} == set(range(1, 8))
observation_headings = [c for c in notebook.cells if c.cell_type == "markdown"
                        and re.search(r"^#{1,6}\s+Observations\b", c.source, re.MULTILINE)]
assert len(observation_headings) == len(observations), "Observations outside step boundaries"
assert not any("100 words" in c.source.lower() for c in notebook.cells if c.cell_type == "markdown")
for index, section in observations:
    step = section.metadata["observations_step"]
    assert section.source.startswith("### Observations\n")
    bullets = [line[2:] for line in section.source.splitlines() if line.startswith("- ")]
    assert bullets and sum(len(line.split()) for line in bullets) == 100
    next_cell = notebook.cells[index + 1]
    assert next_cell.cell_type == "markdown" and re.match(rf"^## {step + 1}\.\s", next_cell.source)
    earlier_steps = [int(match.group(1)) for c in notebook.cells[:index] if c.cell_type == "markdown"
                     for match in [re.match(r"^## (\d)\.\s", c.source)] if match]
    assert earlier_steps[-1] == step, "Observations precede the corresponding outputs"
insights = next(c for c in notebook.cells if c.cell_type == "markdown" and c.source.startswith("## Final insights"))
insight_bullets = [line[2:] for line in insights.source.splitlines() if line.startswith("- ")]
assert sum(len(line.split()) for line in insight_bullets) == 300
for heading in ("## Final insights", "## Recommendations", "## Conclusion"):
    assert any(c.cell_type == "markdown" and c.source.startswith(heading) for c in notebook.cells)
guides = [c for c in notebook.cells if c.metadata.get("code_heading")]
assert len(guides) == len(code)
visuals = [c for c in guides if c.metadata["code_heading"]["figures"]]
assert len(visuals) == 17
assert not any(c.metadata.get("visualization") for c in notebook.cells), "Old subtitles remain beside plots"
for index, cell in enumerate(notebook.cells):
    if cell.cell_type != "code":
        continue
    preceding = notebook.cells[index - 1]
    assert preceding.cell_type == "markdown" and preceding.source.startswith("#### ")
    guide = preceding.metadata["code_heading"]
    assert guide["source_cell"] == cell.id
    assert guide["figures"] == figure_names(cell.source)
    assert not preceding.get("attachments"), "A subtitle contains a displaced plot"
    plot_outputs = [o for o in cell.outputs if "image/png" in o.get("data", {})]
    assert len(plot_outputs) == len(guide["figures"]), "Plot and preceding subtitle do not correspond"

# Build in memory to check the executed sources without replacing their outputs.
with patch("nbformat.write"), redirect_stdout(io.StringIO()):
    generated = runpy.run_path(str(ROOT / "scripts/build_notebook.py"))["nb"]
assert [c.source for c in code] == [c.source for c in generated.cells if c.cell_type == "code"], "Notebook code differs from builder"

for key, filename in (
    ("ranking", "ranking_metrics"), ("positive_ranking", "ranking_positive_only"),
    ("accuracy", "accuracy_rmse_mae"), ("accuracy_tests", "accuracy_paired_tests"),
    ("beyond_accuracy", "beyond_accuracy"), ("all_pairs", "ndcg_all_pairs_holm"),
):
    actual = pd.read_csv(ROOT / f"reports/results/{filename}.csv")
    expected = pd.DataFrame(results[key])
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-10, atol=1e-12)

for row in results["ranking"] + results["positive_ranking"]:
    assert all(0 <= row[key] <= 1 for key in ("precision", "recall", "ndcg", "map", "hit"))
for row in results["accuracy"]:
    assert row["RMSE_ci_low"] <= row["RMSE"] <= row["RMSE_ci_high"]
for row in results["all_pairs"]:
    assert row["p_holm"] is not None and 0 <= row["p_holm"] <= 1
for case in results["case_studies"].values():
    history = pd.read_csv(ROOT / "reports/results" / case["full_history_file"])
    slate = pd.read_csv(ROOT / "reports/results" / case["top10_file"])
    assert len(history) == case["n_history"]
    assert len(slate) == 10 and slate["product"].is_unique
    chosen = slate.loc[slate["product"] == case["recommended_product"]].iloc[0]
    assert int(chosen["rank"]) == case["hybrid_rank"]
    assert not set(slate["product"]) & set(history["product"])

provenance = results["provenance"]
assert provenance["dataset_sha256"] == hashlib.sha256((ROOT / "data/ratings_Beauty.csv").read_bytes()).hexdigest()
for name, checksum in provenance["source_sha256"].items():
    source_path = ROOT / name.replace("\\", "/")
    assert hashlib.sha256(source_path.read_bytes()).hexdigest() == checksum, f"Changed source: {name}"

report_path = ROOT / "reports/Case_Study_Part2_Report.docx"
assert set(report_path.parent.glob("*.docx")) == {report_path}, "Keep only the corrected report"
doc = Document(report_path)
text = "\n".join([p.text for p in doc.paragraphs] + [c.text for t in doc.tables for row in t.rows for c in row.cells])
assert "[figure missing:" not in text
assert not re.search(r"\b(?:TODO|FIXME|NaN)\b", text)
assert "Requirement audit" in text and "No surveys, interviews" in text
assert doc.core_properties.author == "Albert Kabore"
assert not doc.core_properties.comments
report_paragraphs = [p.text for p in doc.paragraphs]
expected_title = "Case Study Part 2- Comprehensive Model Evaluation & Interpretability"
assert doc.core_properties.title == expected_title
assert expected_title in report_paragraphs[:12], "The cover must use the requested title"
assert not re.search(r"\bappend(?:ix|ices|ixes)\b", text, re.IGNORECASE), "Appendices must be removed"
assert not [p.text for p in doc.paragraphs if p.style.name.startswith("Heading")
            and re.search(r"\bobservations\b", p.text, re.IGNORECASE)], "Observations must be notebook-only"
assert "Albert Kabore" in report_paragraphs[:12]
assert affiliation in report_paragraphs[:12]
insights_start = report_paragraphs.index("9.1 Final insights") + 1
insights_end = report_paragraphs.index("9.2 Tradeoffs and next actions")
assert sum(len(p.split()) for p in report_paragraphs[insights_start:insights_end]) == 300
marks = ("powerpluswatermarkobject", "watermark", "generated by python-docx", "chatgpt", "openai")
with zipfile.ZipFile(report_path) as package:
    for name in package.namelist():
        if name.endswith(".xml"):
            xml = package.read(name).decode("utf-8").lower()
            assert not any(mark in xml for mark in marks), f"Unexpected document mark in {name}"
for path in (ROOT / "reports/figures").glob("*.png"):
    with Image.open(path) as picture:
        assert not picture.info.get("Software"), f"Default producer tag in {path.name}"

print(f"Validated {len(code)} executed code cells, numerical exports, source/data hashes, "
      f"{len(doc.tables)} report tables, and {len(doc.inline_shapes)} figures. No conventional document watermark found.")
print("Author/affiliation, observations only between steps, 300-word final insights in both files, "
      "no observation sections in the report, and Markdown subtitles immediately before code verified.")

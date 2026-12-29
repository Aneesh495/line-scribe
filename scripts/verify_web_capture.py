"""Admit only the bundled synthetic native geometry demonstration."""
import hashlib
import json
import os
from pathlib import Path

root = Path("web/evidence/capture")
manifest = json.loads((root / "evidence_manifest.json").read_bytes())
report = json.loads((root / "verification_report.json").read_bytes())
document = json.loads((root / "g05_document.json").read_bytes())
allowed = {"g05_oblique_input.png", "g05_oblique_demo.pdf", "g05_oblique_demo.alto.xml",
           "g05_oblique_demo.txt", "g05_document.json", "g05_pdf_alignment_audit.json"}
assert {x["path"] for x in manifest["files"]} == allowed
assert {x.name for x in root.iterdir()} == allowed | {"evidence_manifest.json", "verification_report.json", "SHA256SUMS.txt"}
assert report["verified"] is True
assert report["source_revision"] == manifest["source_revision"] == os.environ["GITHUB_SHA"]
assert document["writer_id"] == "w_demo_oblique" and document["document_id"] == "doc_demo_oblique"
assert document["source_filename"] == "g05_oblique_input.png"
for entry in manifest["files"]:
    data = (root / entry["path"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == entry["sha256"]
assert document["round_trip_audit"]["passed"] and document["revisions"]
assert {line["id"] for line in document["layout"]["lines"] if not line["excluded"]} == {line["line_id"] for line in document["lines"]}
print("Only the synthetic native fixture, exact original artifacts and independent verifier report admitted.")

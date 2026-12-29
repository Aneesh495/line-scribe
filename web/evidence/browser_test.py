"""Validate original native geometry, revisions, exact exports and mobile browser."""
import hashlib
import json
import os
import sys
from urllib.request import urlopen
from playwright.sync_api import sync_playwright


def run(base):
    def get(name):
        with urlopen(base + "capture/" + name, timeout=30) as response:
            return json.load(response)
    document, manifest, report = map(get, ("g05_document.json", "evidence_manifest.json", "verification_report.json"))
    assert report["verified"] and manifest["source_revision"] == os.environ["GITHUB_SHA"]
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900}, accept_downloads=True)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(base, wait_until="networkidle")
        page.locator("#view").wait_for()
        count = len(document["layout"]["lines"])
        assert page.locator("#page polygon").count() == count
        assert page.locator("#count").inner_text() == str(count)
        assert page.locator("#page image").count() == 1
        assert page.locator("#page").get_attribute("viewBox") == f"0 0 {document['original_width']} {document['original_height']}"
        for segment in document["layout"]["lines"]:
            if segment["excluded"]:
                continue
            line_id = segment["id"]
            page.select_option("#line", line_id)
            line = next(x for x in document["lines"] if x["line_id"] == line_id)
            assert page.locator("#recognized").text_content() == (line["recognized_text"] or "(empty)")
            assert page.locator("#effective").text_content() == (line["effective_text"] or "(empty)")
            assert line["lattice"]["model_version"] in page.locator("#model").text_content()
            assert page.locator("#page polygon.selected").get_attribute("data-line") == line_id
            points = page.locator("#page polygon.selected").get_attribute("points").split()
            actual = [tuple(map(float, p.split(","))) for p in points]
            expected = [(p["x"], p["y"]) for p in segment["original_polygon"]["points"]]
            assert actual == expected
            page.locator("#show-words").check()
            assert page.locator("#page rect.word").count() == len(line["words"])
            page.locator("#show-words").uncheck()
        page.locator("#show-lines").uncheck()
        assert page.locator("#page polygon").count() == 0
        for name in ("g05_oblique_demo.pdf", "g05_oblique_demo.alto.xml", "g05_document.json"):
            item = next(e for e in manifest["files"] if e["path"] == name)
            with page.expect_download() as info:
                page.locator(f'a[download="{name}"]').click()
            with open(info.value.path(), "rb") as file:
                assert hashlib.sha256(file.read()).hexdigest() == item["sha256"]
        page.set_viewport_size({"width": 375, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), page.evaluate("Array.from(document.querySelectorAll('body *')).filter(e=>e.getBoundingClientRect().right>innerWidth+1).map(e=>[e.tagName,e.id,e.className?.baseVal||e.className]).slice(0,20)")
        assert not errors, errors
        browser.close()
    print("Native geometry, immutable/corrected transcripts, exact PDF/ALTO/document downloads and mobile verified.")


if __name__ == "__main__":
    run(sys.argv[1])

"""Integrity checks for the checked-in atlas and its primary-record links."""
import importlib.util
import json
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_atlas", REPO / "scripts/build_research_index.py")
atlas = importlib.util.module_from_spec(spec)
spec.loader.exec_module(atlas)

class TestResearchAtlas(unittest.TestCase):
    def test_generated_files_current(self):
        for name, content in atlas.make(REPO).items():
            self.assertEqual((REPO / "docs/research" / name).read_text(), content, name)

    def test_history_covers_all_headings(self):
        entries = atlas.history_entries(REPO)
        lines = (REPO / "docs/history.md").read_text().splitlines()
        self.assertEqual(len(entries), sum(line.startswith(("## ", "### ")) for line in lines))
        self.assertTrue(all(1 <= e["first_line"] <= e["last_line"] <= len(lines) for e in entries))

    def test_edges_resolve(self):
        data = json.loads((REPO / "docs/research/INDEX.json").read_text())
        ids = {x["id"] for kind in ("sources", "ideas", "internal") for x in data[kind]}
        for edge in data["edges"]:
            self.assertIn(edge["source"], ids)
            self.assertIn(edge["target"], ids)

    def test_experiment_documents_are_in_the_atlas(self):
        """A registered experiment (docs/exp*.md, docs/e1*.md) must be linked from an internal record."""
        internal = json.loads((REPO / "docs/research/internal.json").read_text())
        linked = {p for r in internal for p in r["paths"]}
        docs = sorted(p.relative_to(REPO).as_posix() for pat in ("exp*.md", "e1*.md") for p in (REPO / "docs").glob(pat))
        missing = [d for d in docs if d not in linked]
        self.assertEqual(missing, [], "add these to docs/research/internal.json")

    def test_readme_status_not_older_than_atlas(self):
        """README's "Current status (YYYY-MM-DD)" must be at least as new as the newest atlas card or results record."""
        import re
        readme = (REPO / "README.md").read_text()
        m = re.search(r"^## Current status \((\d{4}-\d{2}-\d{2})\)", readme, re.M)
        self.assertIsNotNone(m, "README needs a '## Current status (YYYY-MM-DD)' heading")
        dates = []
        for card in (REPO / "docs/research/ideas").glob("r-*.md"):
            meta = re.search(r"^<!-- atlas: (.*?) -->$", card.read_text(), re.M)
            if meta and json.loads(meta.group(1)).get("updated"):
                dates.append(json.loads(meta.group(1))["updated"])
        for d in (REPO / "docs/results").iterdir():
            hit = re.search(r"(\d{4}-\d{2}-\d{2})$", d.name)
            if hit:
                dates.append(hit.group(1))
        newest = max(dates)
        self.assertGreaterEqual(m.group(1), newest, f"README status {m.group(1)} is older than the atlas ({newest})")

if __name__ == "__main__":
    unittest.main()

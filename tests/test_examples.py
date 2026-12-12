import contextlib
import io
import json
from pathlib import Path
import re
import unittest

from examples import travel_search as search


ROOT = Path(__file__).resolve().parents[1]


class TravelSearchTests(unittest.TestCase):
    def setUp(self):
        self.catalog = search.load_catalog()

    def test_postings_and_segmentation(self):
        postings = search.build_index(self.catalog)
        self.assertEqual(postings["酒店"], {"T01": 2, "T03": 1})
        terms = search.tokenize("杭州西湖酒店", postings)
        self.assertEqual(terms, ["杭州", "西湖", "酒店"])
        self.assertEqual(search.boolean_search(postings, terms), ["T01"])
        self.assertEqual(search.boolean_search(postings, ["酒店", "未知"]), [])

    def test_lexical_scores(self):
        query = ["西湖", "酒店", "酒店"]
        for method, expected in (("tfidf", 4.268511325463507), ("bm25", 1.5865102335695824)):
            with self.subTest(method=method):
                ranking = search.rank_lexical(self.catalog, query, method)
                self.assertEqual([doc_id for doc_id, score in ranking], ["T01", "T03"])
                self.assertAlmostEqual(ranking[0][1], expected)
        self.assertEqual(search.rank_lexical([], query), [])

    def test_constraints_and_ambiguity(self):
        self.assertIsNone(search.link_poi("西湖"))
        self.assertEqual(search.link_poi("西湖", "杭州"), "poi:hz-west-lake")
        self.assertIsNone(search.extract_constraints("杭州苏州酒店").city)
        result = search.search(self.catalog, "杭州酒店 ６８０元以内 必须可退款", top_k=1)
        self.assertEqual([doc_id for doc_id, score in result], ["T01"])
        self.assertEqual(search.search(self.catalog, "杭州酒店 679元以内"), [])

    def test_dense_retrieval(self):
        self.assertIsNone(search.cosine([0, 0], [1, 2]))
        with self.assertRaises(ValueError):
            search.cosine([1], [1, 2])
        result = search.search(self.catalog, "带娃住宿", method="dual", top_k=2)
        self.assertEqual([doc_id for doc_id, score in result], ["T03", "T01"])

    def test_lesson_code_blocks(self):
        lessons = [f"day-{day:02d}.md" for day in range(1, 9)]
        lessons.extend(["day-12.md", "day-12-5.md", "day-13.md", "day-14.md", "day-18.md", "day-19.md", "day-21-5.md"])
        for filename in lessons:
            path = ROOT / "docs/course" / filename
            blocks = re.findall(r"^(```|~~~)python\n(.*?)^\1$", path.read_text(encoding="utf-8"), re.M | re.S)
            with self.subTest(lesson=filename):
                self.assertTrue(blocks)
                for _, block in blocks:
                    with contextlib.redirect_stdout(io.StringIO()):
                        exec(compile(block, str(path), "exec"), {})

    def test_notebook_cells(self):
        path = ROOT / "docs/resources/travel-search.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        namespace = {}
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                with self.subTest(cell=cell["id"]), contextlib.redirect_stdout(io.StringIO()):
                    exec(compile("".join(cell["source"]), str(path), "exec"), namespace)

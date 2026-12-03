"""Citation checker: pure-function checks, no Ollama needed.

Run: .venv/bin/python tests/test_citations.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from schopenhauer_rag.corpus import Chunk, Hit
from schopenhauer_rag.generation import check_citations

HITS = [
    Hit(0.9, 0.2, Chunk("02_什么是人格.txt", "02_什么是人格:016", "忧郁根源于体质", "02", paragraph_id=16)),
    Hit(0.8, 0.1, Chunk("02_什么是人格.txt", "02_什么是人格:019", "阴郁者所受困厄多半出于想象", "02", paragraph_id=19)),
    Hit(0.7, 0.1, Chunk("03_人能拥有什么.txt", "03_人能拥有什么:018", "劝告娶贫家女子者", "03", paragraph_id=18)),
    Hit(0.6, 0.0, Chunk("03_人能拥有什么.txt", "03_人能拥有什么:030", "没有提到妻子与子女", "03", paragraph_id=30)),
]

def run():
    cases = [
        # (name, answer, expect_valid, expect_cited_count, expect_unknown_count)
        ("canonical full ref", "忧郁根源于体质[02_什么是人格.txt#02_什么是人格:016]", True, 1, 0),
        ("short variants resolve to same chunk", "A[03_人能拥有什么.txt#018] B[02_什么是人格:019]", True, 2, 0),
        ("two citations same chunk dedupe", "A[02_什么是人格.txt#02_什么是人格:016] B[02_什么是人格:016]", True, 1, 0),
        ("number beyond evidence list", "A[03_人能拥有什么.txt#03_人能拥有什么:099]", False, 0, 1),
        ("stitched ref: wrong file + real number", "A[02_什么是人格.txt#03_人能拥有什么:018]", False, 0, 1),
        ("positional [1] style not emitted by prompt, treated as chunk 001 -> unknown", "A[1]", False, 0, 0),
        ("no citation at all", "叔本华认为忧郁根源于体质。", False, 0, 0),
        ("bracketed non-citation word ignored", "见[注]所述[02_什么是人格.txt#02_什么是人格:019]", True, 1, 0),
        ("range style rejected as unknown", "A[02_什么是人格.txt#02_什么是人格:016-019]", False, 0, 1),
        ("valid + invalid mixed", "A[02_什么是人格.txt#02_什么是人格:016] B[02_什么是人格.txt#02_什么是人格:777]", False, 1, 1),
        ("number only, unique across hits", "A[03_人能拥有什么:018]", True, 1, 0),
    ]
    failed = 0
    for name, ans, ok, n_cited, n_unknown in cases:
        r = check_citations(ans, HITS)
        good = (r.valid == ok and len(r.cited) == n_cited and len(r.unknown) == n_unknown)
        failed += not good
        print(f"{'PASS' if good else 'FAIL'} | {name:58} valid={r.valid} cited={list(r.cited)} unknown={list(r.unknown)}")
    print("citation checks", "passed" if not failed else f"FAILED ({failed})")
    return 1 if failed else 0

if __name__ == "__main__":
    raise SystemExit(run())

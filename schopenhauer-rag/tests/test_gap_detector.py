"""Unit checks for the gap detector. Run: .venv/bin/python tests/test_gap_detector.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gap_detector import gap_statements

CASES = [
    # (label, answer, expect_hard, expect_soft)
    ("false gap as closing label — the real defect",
     "叔本华认为人生在痛苦与无聊间摆动[02_什么是人格.txt#02_什么是人格:025]。缺口：没有更多关于钟摆的细节。", 1, 0),
    ("evidence-asserted gap",
     "人格是幸福的首要因素[02_什么是人格.txt#02_什么是人格:003]。但证据没有提及财富的具体数额。", 1, 0),
    ("book-quoted sentence is not a gap",
     "书中写道「我没有提到妻子与子女」[03_人能拥有什么.txt#03_人能拥有什么:030]。", 0, 0),
    ("quoted soft adjective is not a gap",
     "作者称闲暇「有限」，但这不影响结论[02_什么是人格.txt#02_什么是人格:033]。", 0, 0),
    ("clean answer",
     "三类需要分别是自然必须、自然不必须、既非自然又非必须[03_人能拥有什么.txt#03_人能拥有什么:002]。", 0, 0),
    ("soft hedge outside quotes",
     "书中对这一问题着墨有限。", 0, 1),
    ("hard wins over soft in one sentence",
     "证据涉及得有限，且没有提及具体做法。", 1, 0),
    ("multi-sentence: only offending one counted",
     "第一句正常。第二句：证据未涉及该点。第三句正常。", 1, 0),
]

def run():
    failed = 0
    for label, ans, n_hard, n_soft in CASES:
        hard, soft = gap_statements(ans)
        ok = len(hard) == n_hard and len(soft) == n_soft
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} | {label:44} hard={len(hard)} soft={len(soft)}")
        if not ok:
            print("       hard:", hard, "\n       soft:", soft)
    print("gap detector", "passed" if not failed else f"FAILED ({failed})")
    return 1 if failed else 0

if __name__ == "__main__":
    raise SystemExit(run())

"""Gap-statement detector: pure functions, no model needed.

Split of responsibility:
  hard gap  — the model asserts the EVIDENCE LIST is incomplete ("缺口：…",
              "证据没有提及…", "书中未涉及…"). On a fully covered question
              this is a defect: it tells the reader a sourced answer is
              unsourced.
  soft gap  — hedges that may legitimately appear inside a quotation or a
              nuanced answer ("有限", "极少", "并未"). Reported as a warning,
              never a failure, because bare adjectives occur in the book's
              own prose.

Anything inside a quotation (「」“”""（）) is ignored: quoting the book's own
sentence "我没有提到妻子与子女" is not the model declaring a gap.
"""
import re

HARD = ["缺口", "证据没有", "证据中没", "证据未", "证据不足", "证据有限",
        "未提及", "未涉及", "没有提及", "没有提供", "没有给出", "无法从证据",
        "不在证据", "书中没有", "书中未", "没有讨论", "没有涉及", "没有直接",
        "未直接", "没有明确", "没有具体", "没有展开", "没有专门"]
# Soft tier must stay narrow: bare 没有 is far too common in ordinary prose
# ("没有心灵渴求的人" describes a subject, not a hole in the evidence) and
# produced false warnings on legitimate answers in the first run.
SOFT = ["有限", "极少", "零星", "并未"]

QUOTED = re.compile(r"[「『“\"（(][^」』”\"）)]*[」』”\"）)]")
SENTENCE = re.compile(r"[^。！？；!?;\n]+[。！？；!?;\n]?")

def _strip_quotes(sentence: str) -> str:
    return QUOTED.sub("", sentence)

def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE.findall(text) if s.strip()]

def gap_statements(answer: str) -> tuple[list[str], list[str]]:
    """Return (hard, soft) offending sentences, quotation content excluded.

    A sentence is classified at most once, and hard wins over soft: a sentence
    that says "证据没有提及" is a hard gap even though it also contains 没有."""
    hard, soft = [], []
    for s in sentences(answer):
        body = _strip_quotes(s)
        if any(m in body for m in HARD):
            hard.append(s)
        elif any(m in body for m in SOFT):
            soft.append(s)
    return hard, soft

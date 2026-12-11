"""Text-format normalization used in the Astra STR experiment."""

from copy import deepcopy
from decimal import Decimal
import re

import compare_str_reports as judge


COUNT_WORDS = {
    "한": 1, "하나": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "네": 4, "넷": 4,
    "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10,
}


def format_correction(field, mention, line):
    literal = mention["literal"].strip()
    if field["kind"] == "number":
        if str(COUNT_WORDS.get(literal)) != field["value"]:
            return None
        pattern = (r"(?<![가-힣])" + re.escape(literal)
                   + r"\s*(?:선행\s*|송금\s*|입금\s*|수신\s*|송신\s*|상대\s*)*"
                   + r"(?:건|곳|개|계좌|입금|송금|거래)")
        return "korean_count" if re.search(pattern, line) else None
    if field["kind"] == "money":
        if re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", literal) is None:
            return None
        if Decimal(literal.replace(",", "")) != Decimal(field["value"]):
            return None
        pattern = r"(?<![A-Za-z])" + re.escape(field["unit"]) + r"\s*[:：]\s*" + re.escape(literal) + r"(?!\d|[.,]\d)"
        return "currency_colon" if re.search(pattern, line, re.I) else None
    return None


def normalize(raw):
    cases = deepcopy(raw)
    updates = []
    for case in cases:
        for method in judge.METHODS:
            row = case[method]
            if row["status"] != "graded":
                continue
            for key, field in row["fields"].items():
                for mention in field["observations"]:
                    if mention["match"]:
                        continue
                    line = row["lines"][mention["line"]]["text"]
                    correction = format_correction(field, mention, line)
                    if correction is None:
                        continue
                    mention["match"] = True
                    updates.append(dict(target=case["target_transaction_id"], method=method, field=key,
                                        format=correction, line=mention["line"]))
                mentions = field["observations"]
                field["status"] = ("missing" if not mentions else
                                   "correct" if all(m["match"] for m in mentions) else "incorrect")
            row["facts_correct"] = sum(f["status"] == "correct" for f in row["fields"].values())
            row["grounded"] = row["facts_correct"] == row["facts_required"] and not row["major_unsupported"]
            row["trace_checks"] = judge.grade_traceability(row["fields"], row["citations"])
            row["trace_correct"] = sum(check["passed"] for check in row["trace_checks"].values())
    return cases, updates

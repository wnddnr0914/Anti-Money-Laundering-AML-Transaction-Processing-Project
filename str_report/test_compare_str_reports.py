import unittest
from pathlib import Path
from unittest.mock import Mock

from compare_str_reports import (
    CheckGrade, CitationGrade, Finding, Mention, Review, VisibleReport, aggregate, citation_inventory,
    grade, is_match, paired_outcomes, parse_time, read_json, read_report, reference_fields, seconds,
)
from str_report import ReportInput


HERE = Path(__file__).resolve().parent


class ReportComparisonTests(unittest.TestCase):
    def setUp(self):
        self.source = ReportInput.model_validate(read_json(HERE / "input_example.json"))
        self.fields = reference_fields(self.source)
        self.lines = [{"text": "X | 2,800 USD", "tag": "tr", "section": "관찰 패턴", "columns": ""},
                      {"text": "입금 후 한 번 송금했다.", "tag": "p", "section": "검토 소견", "columns": ""},
                      {"text": "근거 거래 · TX000001, TX999999", "tag": "small", "section": "검토 소견", "columns": ""},
                      {"text": "TX000002 | 1,000", "tag": "tr", "section": "증빙 거래", "columns": ""}]

    def test_independent_aggregates(self):
        self.assertEqual(self.fields["sender_count"]["value"], "2")
        self.assertEqual(self.fields["sender_sum_USD"]["value"], "3000")
        self.assertEqual(self.fields["gap"]["value"], "240")
        self.assertNotIn("receiver_count", self.fields)

    def test_dates_duration_and_boundaries(self):
        self.assertEqual(parse_time("2022-11-01 10:07:00 UTC (+00:00)"),
                         parse_time("2022-11-01T19:07:00+09:00"))
        self.assertEqual(seconds("37시간 50분 33초"), 136233)
        mention = Mention(field="amount", line=0, literal="2,800", unit="USD")
        self.assertTrue(is_match(self.fields["amount"], mention, "2,800 USD"))
        self.assertFalse(is_match(self.fields["amount"], mention, "12,800 USD"))
        self.assertFalse(is_match(self.fields["amount"], mention, "2,800 EUR"))
        self.assertFalse(is_match(self.fields["amount"], mention, "-2,800 USD"))
        self.assertFalse(is_match(self.fields["amount"], mention, "2,800 EUR, 3,000 USD"))
        self.assertFalse(is_match(self.fields["amount"], mention.model_copy(update={"literal": "2,801"}),
                                  "2,801 USD"))

    def test_consecutive_citations_and_failures(self):
        refs = citation_inventory(self.lines, {"TX000001", "TX000002"})
        self.assertEqual([(r["tx_id"], r["claim_line"]) for r in refs], [("TX000001", 1), ("TX999999", 1)])
        model = Mock()
        model.invoke.return_value = Review(
            mentions=[Mention(field="amount", line=0, literal="2,800", unit="USD")],
            citations=[CitationGrade(index=i, supported=True, reason="예시") for i in (0, 1)],
            major_unsupported=[Finding(line=1, reason="테스트")], specificity=0,
            specificity_reason="누락", specificity_lines=[], observation_checks=[],
            scope_checks=[CheckGrade(key="receiver_history", passed=False, lines=[], reason="누락")])
        row = grade(self.source, self.lines, model)
        self.assertEqual(row["facts_correct"], 1)
        self.assertFalse(row["citations"][1]["supported"])
        self.assertFalse(row["grounded"])
        summary = aggregate([row, {"status": "generation_failure", "facts_required":len(self.fields)}])
        self.assertEqual(summary["requests"], 2)
        self.assertEqual(summary["fact_match_rate"], 1 / (len(self.fields) * 2))
        self.assertEqual(summary["citation_precision"], 0.5)
        self.assertIsNone(aggregate([{"status":"judge_error", "facts_required":9}])["grounded_rate"])
        self.assertEqual(read_report(None, "TX000003"), ("not_generated", []))

    def test_traceability_of_currency_totals_and_conflicting_prose(self):
        payload = self.source.model_dump()
        payload["subgraph"]["edges"][0]["currency"] = "EUR"
        source = ReportInput.model_validate(payload)
        row = dict(tag="tr", section="관찰 패턴", columns="관찰 항목 | 계산 결과 | 근거 거래")
        amount_row = dict(tag="p", section="검토 소견", columns="")
        lines = [dict(row, text="합계 | 1,000 EUR 및 2,000 USD | TX000001, TX000002"),
                 dict(amount_row, text="대상 거래 금액은 2,800 USD."),
                 dict(amount_row, text="대상 거래 금액은 2,801 USD."),
                 dict(amount_row, text="제공된 범위에서 수신 계좌 선행 입금 미확인.")]
        model = Mock()
        model.invoke.return_value = Review(
            mentions=[Mention(field=k, line=i, literal=v, unit=u) for k, i, v, u in
                      [("sender_sum_EUR", 0, "1,000", "EUR"), ("sender_sum_USD", 0, "2,000", "USD"),
                       ("amount", 1, "2,800", "USD"), ("amount", 2, "2,801", "USD")]],
            citations=[CitationGrade(index=i, supported=True, reason="집계에 포함") for i in (0, 1)],
            major_unsupported=[], specificity=0, specificity_reason="누락", specificity_lines=[],
            scope_checks=[CheckGrade(key="receiver_history", passed=True, lines=[3], reason="범위 표시")],
            observation_checks=[])
        graded = grade(source, lines, model)
        self.assertFalse(graded["trace_checks"]["sender_sum_EUR"]["passed"])
        self.assertEqual(graded["trace_checks"]["sender_sum_USD"]["attempts"][0]["extra_ids"], ["TX000001"])
        self.assertEqual(graded["fields"]["amount"]["status"], "incorrect")
        self.assertTrue(graded["scope_passed"])

        lines[0] = dict(row, text="합계 (EUR) | 1,000 EUR | TX000001")
        lines.append(dict(row, text="합계 (USD) | 2,000 USD | TX000002"))
        model.invoke.return_value.mentions[1].line = 4
        graded = grade(source, lines, model)
        self.assertEqual(graded["trace_correct"], 2)
        self.assertTrue(graded["trace_checks"]["sender_sum_USD"]["passed"])

    def test_visible_sections_and_pair_counts(self):
        parser = VisibleReport()
        parser.feed("<body><h2>검토 소견</h2>설명 문구<h2>미확인 사항</h2><ul><li>원장</li></ul></body>")
        self.assertEqual(parser.lines[-1]["section"], "미확인 사항")
        detail = lambda a, b: {"baseline": {"grounded": a}, "candidate": {"grounded": b}}
        self.assertEqual(paired_outcomes([detail(True, True), detail(False, True), detail(None, True)]),
                         dict(both_pass=1, candidate_only=1, baseline_only=0, both_fail=0, judge_pending=1))


if __name__ == "__main__":
    unittest.main()

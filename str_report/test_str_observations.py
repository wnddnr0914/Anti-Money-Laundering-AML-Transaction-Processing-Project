import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import str_report as report


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.payload = json.loads(Path(__file__).with_name("input_example.json").read_text("utf-8-sig"))
        self.review = {"review_reasons": [{"text": "지급 목적을 확인하기 위해 정산 내역을 대조할 필요가 있다.",
                                          "evidence_ids": ["TX000003"]}],
                       "unknowns": ["지급 목적을 확인할 정산 자료"]}

    def generate(self):
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = self.review
        with patch.object(report, "create_openai_model", return_value=model):
            return report.generate_str_report(self.payload)

    def test_sender_and_receiver_scopes_and_units(self):
        edges = self.payload["subgraph"]["edges"]
        for tx, source, dest, currency, amount, time in [
            ("r1", "A", "D", "EUR", "10.01", "10:01"),
            ("r2", "A", "D", "USD", "2", "10:02"),
            ("r3", "D", "D", "USD", "300", "10:02"),
            ("r4", "C", "D", "USD", "400", "10:07"),
            ("r5", "A", "D", "USD", "500", "10:08"),
        ]:
            edges.append(dict(id=tx, source=source, target=dest, currency=currency, amount=amount,
                              timestamp=f"2022-11-01T{time}:00Z", is_target=False))
        result = self.generate()
        self.assertEqual(result["errors"], [])
        facts = result["facts"]
        self.assertEqual(facts["incoming_total_0"]["value"], "3000")
        self.assertEqual(facts["incoming_receiver_accounts"]["value"], "1")
        self.assertEqual(facts["incoming_receiver_count"]["evidence_ids"], ["r1", "r2"])
        for i, expected in enumerate([("10.01", "EUR"), ("2", "USD")]):
            fact = facts[f"incoming_receiver_total_{i}"]
            self.assertEqual((fact["value"], fact["unit"]), expected)
        self.assertIn("3,000 USD", result["final_report_html"])
        self.assertIn("10.01 EUR", result["final_report_html"])

    def test_partial_history_and_target_only(self):
        self.assertNotIn("incoming_receiver_count", self.generate()["facts"])
        self.payload["subgraph"]["edges"] = self.payload["subgraph"]["edges"][-1:]
        self.payload["explanation"] = self.payload["typology_analysis"] = None
        with patch.object(report, "create_openai_model", side_effect=AssertionError("unexpected LLM call")):
            limited = report.generate_str_report(self.payload)
        self.assertEqual(limited["errors"], [])
        self.assertNotIn("incoming_count", limited["facts"])
        self.payload["subgraph"].update(incoming_history_complete=True, analysis_start="2022-11-01T09:00:00Z",
                                       analysis_end=self.payload["target_transaction"]["timestamp"])
        complete = self.generate()
        self.assertEqual(complete["errors"], [])
        self.assertEqual(complete["facts"]["incoming_count"]["value"], "0")
        self.assertNotIn("incoming_receiver_count", complete["facts"])

    def test_llm_cannot_substitute_target_amount_for_incoming_total(self):
        self.review["review_reasons"][0]["text"] = "입금 합계는 {{target_amount}}이다."
        result = self.generate()
        self.assertEqual(result["status"], "needs_review")
        self.assertIsNone(result["final_report_html"])


if __name__ == "__main__":
    unittest.main()

"""CPU integration test using a real Part 1 smoke checkpoint and shuffled CSV."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch

import part3
from fraudgt import cli
from fraudgt.runtime import LoaderSettings
from fraudgt.storage import file_record, read_json
from typology import B5TwoHead, class_weights, metrics, read_types


class Part3Test(unittest.TestCase):
    def test_live_alert_gate(self):
        from types import SimpleNamespace

        b5 = part3.MultiFraudGT(5)
        model = B5TwoHead(b5, class_weights(np.array([3])))
        model.train()
        self.assertFalse(b5.training)
        self.assertFalse(any(p.requires_grad for p in b5.parameters()))
        batch = SimpleNamespace(query_index=torch.tensor([[0, 1, 0], [1, 0, 1]]))
        encoded = torch.zeros(2, 64), {}, torch.zeros(3, 64)
        with patch.object(b5, "encode", return_value=encoded), patch.object(
                b5.post_gt, "forward", return_value=torch.tensor([-1., 0., 1.])):
            scores, labels, confidence = model.predict(batch)
        self.assertEqual(labels.tolist(), [-1, -1, 3])
        self.assertEqual(confidence.tolist(), [-1., -1., 1.])
        self.assertEqual(scores[1].item(), 0.5)

    def test_metrics(self):
        result = metrics(np.array([0, 1, -1]), np.array([0, -1, 0]))
        self.assertAlmostEqual(result["macro_f1_fixed"], (2/3)/17)
        self.assertEqual(result["typed_false_positive"], 1)
        self.assertEqual(result["accuracy"], .5)
        w = class_weights(np.array([0, 0, 0, 0, 1]))
        self.assertAlmostEqual(float(w[1]/w[0]), 2.)
        self.assertEqual(float(w[2:].sum()), 0.)

    def test_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "SAML-D.csv"
            with data.open("w", encoding="utf8") as stream:
                stream.write("Time,Date,Sender_account,Receiver_account,Amount,Payment_currency,"
                             "Received_currency,Payment_type,Is_laundering,Laundering_type\n")
                for i in reversed(range(100)):
                    label = int(i % 3 == 0)
                    name = ("Cycle" if i % 2 else "Fan_In") if label else "Normal"
                    stream.write(f"00:{i//60:02}:{i%60:02},2023-01-01,{i%8},{(i+1)%8},"
                                 f"{i+10},Euro,Euro,ACH,{label},{name}\n")
            with self.assertRaises(ValueError):
                read_types(data, np.array([1]), np.array([0]))
            settings = {k: (LoaderSettings(0, 4, prefetch=0), [])
                        for k in ("train", "inference")}
            with patch.object(cli, "profile_settings", lambda *a, **kw: settings):
                cli.main(["train", "--mode", "smoke", "--variant", "B5", "--device", "cpu",
                          "--threads", "1", "--root", tmp, "--cache", str(root / "cache"),
                          "--data-path", str(data)])
            run = next((root / "smoke/runs").glob("*-B5"))
            out = root / "heads" / run.name
            files = {p: file_record(p) for p in run.rglob("*") if p.is_file()}
            argv = ["part3.py", "train", "--mode", "smoke", "--b5-run", str(run),
                    "--cache", str(root / "local"), "--data-path", str(data), "--output",
                    str(root / "heads"), "--epochs", "2", "--device", "cpu", "--microbatch", "4"]
            with patch.object(sys, "argv", argv):
                part3.main()
                first = pq.read_table(out / "test_predictions.parquet")
                argv[1] = "evaluate"
                part3.main()
            second = pq.read_table(out / "test_predictions.parquet")
            self.assertTrue(first.equals(second))
            original = pq.read_table(run / "evaluation/test_predictions.parquet")
            for col in ("edge_id", "p_illicit", "y_pred"):
                self.assertTrue(first[col].equals(original[col]))
            self.assertTrue(np.array_equal(first["type_id"].to_numpy() >= 0, first["y_pred"].to_numpy()))
            self.assertTrue(set(first["type_name"].to_pylist()) <= {None, "Cycle", "Fan_In"})
            self.assertEqual(read_json(out / "test_metrics.json")["typology"]["support"], 5)
            self.assertEqual(files, {p: file_record(p) for p in run.rglob("*") if p.is_file()})


if __name__ == "__main__":
    unittest.main()

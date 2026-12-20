"""scripts/fetch_model.py with a fake S3: nothing goes over the network."""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from botocore.exceptions import NoCredentialsError

from src import predict

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_model", ROOT / "scripts" / "fetch_model.py")
fetch_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_model)


class FetchModel(unittest.TestCase):
    def test_saves_where_predict_looks(self):
        self.assertEqual(fetch_model.MODEL_DIR, predict.MODEL_DIR)

    def test_missing_env_is_named(self):
        with mock.patch.dict(os.environ, {"MODEL_BUCKET": "b", "MODEL_PREFIX": ""}), \
                mock.patch.object(fetch_model.boto3, "client") as client:
            with self.assertRaises(SystemExit) as stop:
                fetch_model.main()
        self.assertIn("MODEL_PREFIX", str(stop.exception))
        client.assert_not_called()

    def test_downloads_both_files(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"MODEL_BUCKET": "b", "MODEL_PREFIX": "/m/v1/"}), \
                mock.patch.object(fetch_model, "MODEL_DIR", Path(tmp)), \
                mock.patch.object(fetch_model.boto3, "client") as client:
            fetch_model.main()
        calls = [c.args for c in client.return_value.download_file.call_args_list]
        self.assertEqual(calls, [("b", f"m/v1/{n}", str(Path(tmp) / n)) for n in fetch_model.FILES])

    def test_s3_failure_is_a_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"MODEL_BUCKET": "b", "MODEL_PREFIX": "m"}), \
                mock.patch.object(fetch_model, "MODEL_DIR", Path(tmp)), \
                mock.patch.object(fetch_model.boto3, "client") as client:
            client.return_value.download_file.side_effect = NoCredentialsError()
            with self.assertRaises(SystemExit) as stop:
                fetch_model.main()
        self.assertIn("IAM role", str(stop.exception))


if __name__ == "__main__":
    unittest.main()

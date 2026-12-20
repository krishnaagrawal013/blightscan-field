"""Download the model from S3 to where src/predict.py expects it.

    MODEL_BUCKET=my-bucket MODEL_PREFIX=some/folder python scripts/fetch_model.py

No keys in the code: boto3 finds them itself (on EC2, from the instance's IAM role).
"""
import os
import sys
from pathlib import Path

import boto3
from boto3.exceptions import Boto3Error
from botocore.exceptions import BotoCoreError, ClientError

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "resnet18_ft_layer4"  # = predict.MODEL_DIR
FILES = ("resnet18_ft_best.pt", "classes.json")


def main() -> None:
    bucket = os.environ.get("MODEL_BUCKET", "").strip()
    prefix = os.environ.get("MODEL_PREFIX", "").strip().strip("/")
    missing = [name for name, value in (("MODEL_BUCKET", bucket), ("MODEL_PREFIX", prefix)) if not value]
    if missing:
        sys.exit(f"ERROR: set the environment variable(s) {', '.join(missing)} "
                 "(docker run -e MODEL_BUCKET=... -e MODEL_PREFIX=...)")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    key = prefix
    try:
        s3 = boto3.client("s3")
        for name in FILES:
            key = f"{prefix}/{name}"
            print(f"downloading s3://{bucket}/{key}", flush=True)
            s3.download_file(bucket, key, str(MODEL_DIR / name))
    except (Boto3Error, BotoCoreError, ClientError) as exc:
        sys.exit(f"ERROR: could not download s3://{bucket}/{key}: {exc}\n"
                 "Check the bucket and prefix, and that this machine's IAM role may read them (s3:GetObject).")


if __name__ == "__main__":
    main()

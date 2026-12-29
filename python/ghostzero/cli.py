"""CLI entrypoint for GhostZero Python SDK."""

from __future__ import annotations

import argparse
import sys
from . import __version__
from .receipts import verify_receipt_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ghostzero-py", description="GhostZero Zero-Weight Python SDK CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("version", help="Print SDK version")
    vr = sub.add_parser("verify-receipt", help="Verify a GhostZero SHA-256 benchmark receipt")
    vr.add_argument("path", help="Path to receipt JSON")

    args = parser.parse_args(argv)
    if args.cmd == "version":
        print(f"ghostzero-py {__version__} (neural_weights_mb=0.0)")
        return 0
    if args.cmd == "verify-receipt":
        res = verify_receipt_file(args.path)
        status = "VALID" if res["valid"] else "INVALID"
        print(f"Receipt Status : {status}")
        print(f"Schema         : {res['schema_version']}")
        print(f"Recorded SHA   : {res['recorded_sha256']}")
        print(f"Computed SHA   : {res['computed_sha256']}")
        return 0 if res["valid"] else 2
    return 1


if __name__ == "__main__":
    sys.exit(main())

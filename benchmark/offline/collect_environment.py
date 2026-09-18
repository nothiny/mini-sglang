"""Write a machine-readable environment manifest before running experiments."""

from __future__ import annotations

import argparse
import json

from experiment_utils import collect_environment, write_json_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Optional local model directory to fingerprint")
    parser.add_argument("--output", required=True, help="Destination JSON file")
    args = parser.parse_args()

    payload = collect_environment(args.model)
    write_json_result(args.output, payload)
    print("EXPERIMENT_ENVIRONMENT=" + json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()

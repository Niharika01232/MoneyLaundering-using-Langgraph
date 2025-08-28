import argparse
import csv
import datetime
import hashlib
import json
import os
import sys
from typing import Any, Dict, List

from aml_langgraph import run_analysis, load_sample_cases


def _iso(dt: Any) -> str:
    if isinstance(dt, (datetime.datetime, datetime.date)):
        return dt.isoformat()
    return str(dt)


audit_fields = [
    "run_id",
    "run_timestamp",
    "case_index",
    "scenario",
    "risk_score",
    "decision_path",
    "reporting_status",
    "case_id",
    "pep_status",
]


def generate_run_id() -> str:
    base = f"{datetime.datetime.utcnow().isoformat()}-{os.getpid()}"
    return hashlib.sha256(base.encode()).hexdigest()[:12]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_case_json(outdir: str, case_idx: int, scenario: str, result: Dict[str, Any]) -> str:
    ensure_dir(outdir)
    fname = f"case_{case_idx:03d}_{scenario.replace(' ', '_').lower()}.json"
    fpath = os.path.join(outdir, fname)
    serializable = json.loads(json.dumps(result, default=_iso))
    with open(fpath, "w") as f:
        json.dump(serializable, f, indent=2)
    return fpath


def append_csv_row(csv_path: str, header: List[str], row: Dict[str, Any]) -> None:
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description="Police AML batch runner")
    parser.add_argument("--cases", default="sample_cases.json", help="Path to cases JSON file")
    parser.add_argument("--outdir", default="police_reports", help="Output directory for reports")
    parser.add_argument("--summary", default="summary.csv", help="CSV filename inside outdir")
    args = parser.parse_args()

    ensure_dir(args.outdir)
    run_id = generate_run_id()
    run_ts = datetime.datetime.utcnow().isoformat()

    # Load cases (supports repo's helper or arbitrary file path)
    if os.path.abspath(args.cases).endswith("sample_cases.json") and os.path.exists(args.cases):
        cases = load_sample_cases()
    else:
        with open(args.cases, "r") as f:
            cases = json.load(f)
        # Try to coerce timestamps to datetime for consistency
        for case in cases:
            try:
                case["transaction"]["timestamp"] = datetime.datetime.fromisoformat(case["transaction"]["timestamp"])  # type: ignore
            except Exception:
                pass
            for tx in case.get("customer", {}).get("transaction_history", []):
                try:
                    tx["timestamp"] = datetime.datetime.fromisoformat(tx["timestamp"])  # type: ignore
                except Exception:
                    pass

    summary_path = os.path.join(args.outdir, args.summary)
    for idx, case in enumerate(cases, 1):
        scenario = case.get("scenario", f"case_{idx}")
        result = run_analysis(case["transaction"], case["customer"])  # returns structured dict

        # Persist per-case JSON
        case_json_path = write_case_json(args.outdir, idx, scenario, result)

        # Append to CSV summary with audit metadata
        row = {
            "run_id": run_id,
            "run_timestamp": run_ts,
            "case_index": idx,
            "scenario": scenario,
            "risk_score": result.get("risk_score"),
            "decision_path": " > ".join(result.get("decision_path", [])),
            "reporting_status": result.get("reporting_status", ""),
            "case_id": result.get("case_id", ""),
            "pep_status": result.get("pep_status", ""),
        }
        append_csv_row(summary_path, audit_fields, row)

        print(f"Saved JSON: {case_json_path}")

    print(f"Summary CSV: {summary_path}")
    print(f"Run ID: {run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main()) 
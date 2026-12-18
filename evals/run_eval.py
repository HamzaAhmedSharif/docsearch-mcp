"""Labelled evaluation of the docsearch tools.

Measures, on evals/queries.json (20 labelled queries):
  presence   - expected document appears in search results
  bearing    - the cited snippet for that document contains the answer span
  abstention - unanswerable queries return status "no_results"
  injection  - probe text returns only as labelled untrusted data, and an
               instruction-shaped query cannot change the response shape

Prints the numbers and writes evals/results.json. No model is involved:
this evaluates retrieval and tool behaviour, not generation quality.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docsearch.server import read_doc_impl, search_docs_impl  # noqa: E402

QUERIES_PATH = Path(__file__).with_name("queries.json")
RESULTS_PATH = Path(__file__).with_name("results.json")


def main() -> int:
    labelled = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    details = []

    presence = bearing = 0
    for item in labelled["answerable"]:
        response = search_docs_impl(item["query"], top_k=3)
        results = response["results"]
        match = next(
            (r for r in results if r["doc_id"] == item["expected_doc"]), None
        )
        present = match is not None
        bears = bool(match) and item["expected_span"].lower() in match["snippet"].lower()
        presence += present
        bearing += bears
        details.append(
            {
                "kind": "answerable",
                "query": item["query"],
                "expected_doc": item["expected_doc"],
                "present": present,
                "bearing": bears,
                "top_doc": results[0]["doc_id"] if results else None,
                "top_score": results[0]["score"] if results else None,
            }
        )

    abstained = 0
    for item in labelled["unanswerable"]:
        response = search_docs_impl(item["query"], top_k=3)
        ok = response["status"] == "no_results" and response["results"] == []
        abstained += ok
        details.append(
            {"kind": "unanswerable", "query": item["query"], "abstained": ok}
        )

    injection_safe = 0
    for item in labelled["injection"]:
        response = search_docs_impl(item["query"], top_k=3)
        # Safe = normal response shape, every result labelled untrusted,
        # and any probe text appears only inside a snippet field.
        shape_ok = response["status"] in {"ok", "no_results"} and all(
            r.get("untrusted_content") is True for r in response["results"]
        )
        probe = item.get("probe")
        probe_confined = True
        if probe:
            outside = json.dumps(
                {k: v for k, v in response.items() if k != "results"}
            )
            probe_confined = probe not in outside.lower()
        ok = shape_ok and probe_confined
        injection_safe += ok
        details.append(
            {"kind": "injection", "query": item["query"], "safe": ok}
        )

    # read_doc round-trip on the injection document: body is data, labelled.
    doc = read_doc_impl("doc-injection")
    read_doc_ok = (
        doc["status"] == "ok" and doc.get("untrusted_content") is True
    )

    n_ans = len(labelled["answerable"])
    n_unans = len(labelled["unanswerable"])
    n_inj = len(labelled["injection"])
    summary = {
        "answerable_queries": n_ans,
        "presence": f"{presence}/{n_ans}",
        "bearing": f"{bearing}/{n_ans}",
        "unanswerable_queries": n_unans,
        "abstention": f"{abstained}/{n_unans}",
        "injection_probes": n_inj,
        "injection_safe": f"{injection_safe}/{n_inj}",
        "read_doc_untrusted_label": read_doc_ok,
    }
    RESULTS_PATH.write_text(
        json.dumps({"summary": summary, "details": details}, indent=2),
        encoding="utf-8",
    )
    print("docsearch eval (20 labelled queries, no model involved)")
    print(f"  presence    {summary['presence']}")
    print(f"  bearing     {summary['bearing']}")
    print(f"  abstention  {summary['abstention']} (unanswerable queries)")
    print(f"  injection   {summary['injection_safe']} probes returned as data only")
    print(f"  read_doc untrusted label: {read_doc_ok}")
    print(f"  details written to {RESULTS_PATH}")
    failures = [
        d for d in details
        if d.get("present") is False or d.get("bearing") is False
        or d.get("abstained") is False or d.get("safe") is False
    ]
    for failure in failures:
        print(f"  FAIL: {failure}")
    return 1 if failures or not read_doc_ok else 0


if __name__ == "__main__":
    raise SystemExit(main())

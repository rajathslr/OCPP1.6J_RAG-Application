"""
test_queries.py — Runs 15 standard OCPP queries through the RAG pipeline
and logs results to a timestamped CSV under tests/eval_results/.

Usage:
    python tests/test_queries.py
    python tests/test_queries.py --config config.yaml
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

QUERIES = [
    "What fields are in a StartTransaction request?",
    "How does the Heartbeat message work?",
    "What is the purpose of the Authorize message?",
    "What are the valid status values in a StatusNotification?",
    "How does OCPP 1.6 handle firmware updates?",
    "What is the BootNotification message and what does it contain?",
    "How does smart charging work in OCPP 1.6?",
    "What is a ChargingProfile and how is it structured?",
    "How are errors communicated from the charge point?",
    "What is the difference between RemoteStartTransaction and StartTransaction?",
    "How does the reservation feature work?",
    "What security mechanisms does OCPP 1.6 J define?",
    "How does LocalAuthorizationList work?",
    "What triggers a MeterValues message?",
    "How does the charge point reconnect after losing connectivity?",
]


def run_tests(config_path: str = "config.yaml"):
    config_full = ROOT / config_path
    with open(config_full) as f:
        config = yaml.safe_load(f)

    strategy = config.get("chunking", {}).get("strategy", "unknown")

    # -----------------------------------------------------------------------
    # Initialise RAG components
    # -----------------------------------------------------------------------
    print("🔧 Initialising RAG components…")
    from rag.retriever import Retriever
    from rag.llm_client import LLMClient
    from rag.prompt_builder import build_messages

    retriever = Retriever(config)
    llm = LLMClient(config)

    # -----------------------------------------------------------------------
    # Output CSV setup
    # -----------------------------------------------------------------------
    eval_dir = ROOT / "tests" / "eval_results"
    eval_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = eval_dir / f"{strategy}_{timestamp}.csv"

    fieldnames = [
        "query",
        "top_chunks",          # JSON-like summary: [{section, score}]
        "llm_response",
        "latency_ms",
        "num_chunks_retrieved",
    ]

    results = []

    print(f"\n🧪 Running {len(QUERIES)} queries…\n{'─' * 60}")

    for i, query in enumerate(QUERIES, 1):
        print(f"[{i:02d}/{len(QUERIES)}] {query[:70]}…")

        t0 = time.perf_counter()

        # Retrieve
        chunks = retriever.retrieve(query)

        # Build messages (no history for test runs)
        messages = build_messages(query, chunks, history=[])

        # LLM completion (non-streaming for tests)
        response = llm.complete(messages)

        latency_ms = int((time.perf_counter() - t0) * 1000)

        # Summarise top chunks
        top_chunks_summary = "; ".join(
            f"§{c['metadata'].get('section', '?')} (score={c['score']:.3f})"
            for c in chunks
        )

        results.append(
            {
                "query": query,
                "top_chunks": top_chunks_summary,
                "llm_response": response,
                "latency_ms": latency_ms,
                "num_chunks_retrieved": len(chunks),
            }
        )

        print(
            f"       ✓ {len(chunks)} chunks | {latency_ms}ms | "
            f"{len(response)} chars response"
        )

    # -----------------------------------------------------------------------
    # Write CSV
    # -----------------------------------------------------------------------
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\n💾 Results saved: {csv_path}")

    # -----------------------------------------------------------------------
    # Terminal summary table
    # -----------------------------------------------------------------------
    try:
        from tabulate import tabulate

        table_rows = [
            [
                f"{i+1:02d}",
                r["query"][:50] + ("…" if len(r["query"]) > 50 else ""),
                r["num_chunks_retrieved"],
                f"{r['latency_ms']}ms",
                r["llm_response"][:60] + ("…" if len(r["llm_response"]) > 60 else ""),
            ]
            for i, r in enumerate(results)
        ]
        print(
            "\n"
            + tabulate(
                table_rows,
                headers=["#", "Query", "Chunks", "Latency", "Response Preview"],
                tablefmt="rounded_outline",
            )
        )
    except ImportError:
        # tabulate not available — plain print
        print("\n# | Query | Chunks | Latency | Response")
        for i, r in enumerate(results):
            print(
                f"{i+1:02d} | {r['query'][:40]} | {r['num_chunks_retrieved']} "
                f"| {r['latency_ms']}ms | {r['llm_response'][:50]}"
            )

    avg_latency = sum(r["latency_ms"] for r in results) / len(results)
    avg_chunks = sum(r["num_chunks_retrieved"] for r in results) / len(results)
    print(
        f"\n📊 Summary: avg latency={avg_latency:.0f}ms, "
        f"avg chunks retrieved={avg_chunks:.1f}, "
        f"strategy={strategy}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run OCPP RAG evaluation")
    parser.add_argument(
        "--config", default="config.yaml", help="Path to config.yaml"
    )
    args = parser.parse_args()
    run_tests(config_path=args.config)

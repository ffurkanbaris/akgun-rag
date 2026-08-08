"""
CLI Query Script
================
Usage:
  python scripts/query.py "What is the main conclusion of the paper?"
  python scripts/query.py "Summary please" --top-k 30 --top-n 3
  python scripts/query.py "Explain the methodology" --stream
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Windows terminal fix: force UTF-8 output to avoid cp1254 emoji errors
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.rag_pipeline import RAGPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query the RAG pipeline from the command line.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("question", help="The question to ask.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        metavar="N",
        help="Number of candidates to retrieve from Qdrant (default from config).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        metavar="N",
        help="Number of chunks to pass to the LLM after reranking (default from config).",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream the answer token by token.",
    )
    parser.add_argument(
        "--show-chunks",
        action="store_true",
        help="Print the retrieved & reranked chunks used to generate the answer.",
    )
    parser.add_argument("--project-id", default="default", help="Project namespace (default: default).")
    parser.add_argument("--user-id", default="default", help="Owner namespace (default: default).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = RAGPipeline()

    print(f"\n[?] Question: {args.question}\n")
    print("-" * 60)

    if args.stream:
        print("[Answer - streaming]\n")
        for item in pipeline.stream_query(
            question=args.question,
            project_id=args.project_id,
            user_id=args.user_id,
            top_k=args.top_k,
            top_n=args.top_n,
        ):
            if item["type"] == "token":
                print(item["content"], end="", flush=True)
        print()
    else:
        result = pipeline.query(
            question=args.question,
            project_id=args.project_id,
            user_id=args.user_id,
            top_k=args.top_k,
            top_n=args.top_n,
        )

        print("[Answer]\n")
        print(result["answer"])

        if result["sources"]:
            print(f"\n[Sources]: {', '.join(result['sources'])}")

        if args.show_chunks:
            print("\n" + "-" * 30)
            print("[Retrieved Chunks]\n")
            for i, chunk in enumerate(result["chunks"], 1):
                score = chunk.get("rerank_score", chunk.get("score", 0))
                src = chunk.get("source", "unknown")
                print(f"[{i}] (score={score:.4f}, source={src})")
                print(chunk["text"][:300])
                print()


if __name__ == "__main__":
    main()

"""
CLI Ingestion Script
====================
Usage:
  python scripts/ingest.py --docs ./data/report.pdf
  python scripts/ingest.py --docs ./data/ --docs https://example.com
  python scripts/ingest.py --docs ./data/ --reset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


from src.ingestion.pipeline import IngestionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest documents into the Qdrant RAG pipeline.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--docs",
        nargs="+",
        required=True,
        metavar="SOURCE",
        help="One or more file paths, directory paths, or URLs to ingest.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop and recreate the Qdrant collection before ingesting.",
    )
    parser.add_argument("--project-id", default="default", help="Project namespace (default: default).")
    parser.add_argument("--user-id", default="default", help="Owner namespace (default: default).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    pipeline = IngestionPipeline()
    stats = pipeline.ingest(
        sources=args.docs,
        project_id=args.project_id,
        user_id=args.user_id,
        reset_collection=args.reset,
    )

    print("\n✅ Ingestion complete!")
    print(f"   Sources processed : {stats['sources']}")
    print(f"   Pages loaded      : {stats['pages_loaded']}")
    print(f"   Chunks created    : {stats['chunks_created']}")
    print(f"   Points upserted   : {stats['points_upserted']}")


if __name__ == "__main__":
    main()

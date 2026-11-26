"""
Demo reset script.

Usage:
    python scripts/reset_demo.py

Deletes and recreates the demo database and FAISS index.
NEVER touches production data.
Idempotent and safe to run repeatedly.
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from demo_db_manager import reset_demo_data, verify_demo_isolation


def main():
    print("=" * 60)
    print("AI Cognitive Partner - Demo Reset")
    print("=" * 60)

    isolation = verify_demo_isolation()
    print(f"\nDemo DB:      {isolation['demo_db_path']}")
    print(f"Demo FAISS:   {isolation['demo_faiss_path']}")
    print(f"Paths isolated: {isolation['paths_are_different']}")

    if not isolation["paths_are_different"]:
        print("\nERROR: Demo and production paths are not isolated! Aborting.")
        sys.exit(1)

    confirm = input("\nThis will delete ALL demo data and recreate it from scratch. Continue? (yes/no): ")
    if confirm.strip().lower() != "yes":
        print("Reset cancelled.")
        return

    result = reset_demo_data()

    if result["status"] == "success":
        print("\nDemo environment reset successfully.")
    else:
        print(f"\nERROR: {result['errors']}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("Demo reset complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()

"""
Demo initialization script.

Usage:
    python scripts/init_demo.py

Creates the isolated demo environment with:
- Demo teacher: demo_teacher / TeacherDemo2026!
- Demo students: demo_student1 / StudentDemo2026!, demo_student2 / StudentDemo2026!
- Demo course: Practical Entrepreneurship
- Demo materials and assignments
- Empty demo FAISS index

Production data (data/local_memory.db, data/faiss_index.bin) is NEVER touched.
"""

import sys
from pathlib import Path

# Ensure project root is on the path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from demo_db_manager import initialize_demo_data, get_demo_credentials, verify_demo_isolation


def main():
    print("=" * 60)
    print("AI Cognitive Partner - Demo Initialization")
    print("=" * 60)

    # Verify isolation before doing anything
    isolation = verify_demo_isolation()
    print("\n[Isolation Check]")
    print(f"  Demo DB:      {isolation['demo_db_path']}")
    print(f"  Demo FAISS:   {isolation['demo_faiss_path']}")
    print(f"  Prod DB:      {isolation['prod_db_path']}")
    print(f"  Prod FAISS:   {isolation['prod_faiss_path']}")
    print(f"  Paths isolated: {isolation['paths_are_different']}")
    print(f"  Production untouched: {isolation['prod_db_exists'] and isolation['prod_faiss_exists']}")

    if not isolation["paths_are_different"]:
        print("\nERROR: Demo and production paths are not isolated! Aborting.")
        sys.exit(1)

    # Initialize demo data (idempotent)
    print("\n[Initializing Demo Data]")
    result = initialize_demo_data()

    if result["status"] == "success":
        print("  Demo environment initialized successfully.")
        if result["users_created"]:
            print(f"  Users: {', '.join(result['users_created'])}")
        if result["courses_created"]:
            print(f"  Courses: {', '.join(result['courses_created'])}")
        if result["assignments_created"]:
            print(f"  Assignments: {', '.join(result['assignments_created'])}")
    else:
        print(f"  ERROR: {result['errors']}")
        sys.exit(1)

    # Show credentials
    print("\n[Demo Login Credentials]")
    creds = get_demo_credentials()
    print(f"  Teacher:    {creds['teacher']['username']} / {creds['teacher']['password']}")
    print(f"              Role: {creds['teacher']['role']} ({creds['teacher']['display_name']})")
    for s in creds["students"]:
        print(f"  Student:    {s['username']} / {s['password']}")
        print(f"              Role: {s['role']} ({s['display_name']})")

    print("\n  NOTE: These are DEMONSTRATION credentials only. Do not use in production.")
    print("\n" + "=" * 60)
    print("Demo initialization complete. You can now run the application.")
    print("=" * 60)


if __name__ == "__main__":
    main()

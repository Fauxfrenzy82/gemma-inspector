import argparse
from app.db import init_db, SessionLocal
from app.collectors.runner import run_ingestion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trigger", default="scheduled")
    args = parser.parse_args()
    init_db()
    with SessionLocal() as db:
        run = run_ingestion(db, trigger=args.trigger)
        print(f"ingestion={run.id} status={run.status} {run.summary}")
        if run.status == "completed_with_errors":
            print(run.errors_json)


if __name__ == "__main__":
    main()

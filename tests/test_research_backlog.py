from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db import Base
from app.collectors.runner import ensure_research_backlog
from app.models import Experiment


def test_research_backlog_is_created_and_idempotent():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        ensure_research_backlog(db)
        first = db.scalars(select(Experiment).order_by(Experiment.experiment_key)).all()
        assert len(first) == 5
        assert all(item.status == "planned" for item in first)
        assert all(item.artifact_uri is None and item.result_summary is None for item in first)
        ensure_research_backlog(db)
        second = db.scalars(select(Experiment)).all()
        assert len(second) == 5

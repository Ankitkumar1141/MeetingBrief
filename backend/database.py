"""
database.py — SQLite engine and session factory.

Uses SQLAlchemy's synchronous engine with check_same_thread=False so that
FastAPI's BackgroundTasks (which run in a thread-pool worker) can safely
reuse a single SQLite file.
"""

import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

load_dotenv()

# Database URL — defaults to a local SQLite file next to the working directory.
DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./meeting_summarizer.db")

# check_same_thread=False is required for SQLite when accessed from multiple
# threads (FastAPI uses a thread pool for sync operations).
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)

# Session factory — each request/background task gets its own session.
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Declarative base shared by all ORM models.
Base = declarative_base()


def get_db():
    """
    FastAPI dependency that yields a DB session and closes it when done.
    Use with `Depends(get_db)` in route handlers.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all tables defined in models.py (called once at startup)."""
    # Import models here to ensure they are registered with Base before
    # create_all is called.
    from backend import models  # noqa: F401
    Base.metadata.create_all(bind=engine)

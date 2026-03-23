"""SQLAlchemy ORM models for persisting predictions.

Design decision – async ORM:
We use SQLAlchemy's async extension (``asyncpg`` driver) so the FastAPI
endpoint doesn't block while writing to Postgres.  Each prediction is
stored as a ``FlowRecord`` row, enabling the dashboard to query
historical anomaly rates and attack-category distributions.
"""

from __future__ import annotations

import datetime
import uuid

from sqlalchemy import Boolean, DateTime, Float, String, Text, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from src.config import DATABASE_URL


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""

    pass


class FlowRecord(Base):
    """A single network flow submission and its prediction result."""

    __tablename__ = "flow_records"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    # Raw features stored as JSON text for auditability.
    raw_features: Mapped[str] = mapped_column(Text, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    is_anomalous: Mapped[bool] = mapped_column(Boolean, nullable=False)
    predicted_category: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)


# ── Engine & session factory ──────────────────────────────────────────
engine = create_async_engine(DATABASE_URL, echo=False, pool_size=5, max_overflow=10)
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def init_db() -> None:
    """Create all tables (idempotent)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_session() -> AsyncSession:  # type: ignore[misc]
    """Dependency-injectable async session generator."""
    async with async_session() as session:
        yield session

from sqlalchemy import ForeignKey, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class MonitorBatch(Base):
    __tablename__ = 'monitor_batches'

    id: Mapped[int] = mapped_column(primary_key=True)
    label: Mapped[str] = mapped_column(String(140))
    run_id: Mapped[int] = mapped_column(ForeignKey('analysis_runs.id'), index=True)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), index=True)
    settings: Mapped[dict] = mapped_column(JSON)
    sealed_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    generated_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text)


class MonitorRequest(Base):
    __tablename__ = 'monitor_requests'

    # 申请按自增编号排定次序；并发提交时不依赖读取计数，避免丢失或重号。
    id: Mapped[int] = mapped_column(primary_key=True)
    batch_id: Mapped[int] = mapped_column(ForeignKey('monitor_batches.id'), index=True)
    label: Mapped[str] = mapped_column(String(140))
    curves: Mapped[dict] = mapped_column(JSON)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))

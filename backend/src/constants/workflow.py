from enum import StrEnum


class Role(StrEnum):
    ADMIN = 'admin'
    ANALYST = 'analyst'
    VIEWER = 'viewer'


class RunStatus(StrEnum):
    COMPLETED = 'completed'
    FAILED = 'failed'


class Decision(StrEnum):
    APPROVED = 'approved'
    REJECTED = 'rejected'


class MonitorStatus(StrEnum):
    OPEN = 'open'
    SEALED = 'sealed'
    GENERATING = 'generating'
    GENERATED = 'generated'
    FAILED = 'failed'

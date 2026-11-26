from pydantic import BaseModel, ConfigDict, Field

from src.domain.schema import DEFAULT_GAIN_SLEW_LIMIT, DEFAULT_PROTECTION_LIMIT


class CurvePoint(BaseModel):
    model_config = ConfigDict(extra='forbid')
    sample_index: int = Field(ge=0)
    attenuation: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class MonitorRequestCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    label: str = Field(min_length=2, max_length=140)
    curves: dict[str, list[CurvePoint]] = Field(min_length=1, max_length=8)


class MonitorSettingsInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    protection_limit: float = Field(default=DEFAULT_PROTECTION_LIMIT, ge=0.0, le=1.0, allow_inf_nan=False)
    gain_slew_limit: float = Field(default=DEFAULT_GAIN_SLEW_LIMIT, ge=0.0, le=2.0, allow_inf_nan=False)


class MonitorBatchCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    run_id: int = Field(gt=0)
    label: str = Field(min_length=2, max_length=140)
    settings: MonitorSettingsInput = Field(default_factory=MonitorSettingsInput)


class MonitorRequestInfo(BaseModel):
    id: int
    position: int
    label: str
    components: list[str]
    point_count: int
    submitted_at: str


class MonitorBatchInfo(BaseModel):
    id: int
    run_id: int
    label: str
    status: str
    created_at: str
    sealed_at: str | None
    generated_at: str | None
    settings: dict
    request_count: int
    exportable: bool

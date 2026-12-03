"""Day 26 - Custom validation: field validators, model validators, computed fields.

Rule of thumb:
  Field(...) constraints   -> one value, simple limits (length, range, pattern)
  @field_validator         -> one value, custom logic or cleaning
  @model_validator         -> rules that involve more than one field
  @computed_field          -> values derived from other fields, included in output
"""
from datetime import date

from pydantic import BaseModel, Field, ValidationError, computed_field, field_validator, model_validator


class BatchSchedule(BaseModel):
    batch_code: str
    trainer: str
    start: date
    end: date
    start_hour: int = Field(ge=7, le=19)  # 2-hour slots between 7 AM and 9 PM
    seats: int = Field(gt=0, le=40)
    enrolled: int = Field(ge=0)

    @field_validator("batch_code", mode="before")
    @classmethod
    def clean_code(cls, v: str) -> str:
        """Runs before type checks: normalise ' ds-dec-01 ' to 'DS-DEC-01'."""
        return str(v).strip().upper()

    @field_validator("batch_code")
    @classmethod
    def code_format(cls, v: str) -> str:
        parts = v.split("-")
        if len(parts) != 3:
            raise ValueError("batch code must look like DS-DEC-01")
        return v

    @model_validator(mode="after")
    def check_dates_and_capacity(self):
        if self.end <= self.start:
            raise ValueError("end date must be after start date")
        if self.enrolled > self.seats:
            raise ValueError(f"enrolled ({self.enrolled}) exceeds seats ({self.seats})")
        return self

    @computed_field
    @property
    def end_hour(self) -> int:
        return self.start_hour + 2

    @computed_field
    @property
    def fill_rate(self) -> float:
        return round(self.enrolled / self.seats, 2)


ok = BatchSchedule(batch_code=" ds-dec-01 ", trainer="Priya Nair", start="2026-12-07", end="2027-01-16",
                   start_hour=19, seats=30, enrolled=24)
print(ok.model_dump())

bad_inputs = [
    dict(batch_code="DS01", trainer="A", start="2026-12-07", end="2027-01-16", start_hour=9, seats=30, enrolled=1),
    dict(batch_code="DS-DEC-02", trainer="A", start="2026-12-07", end="2026-12-01", start_hour=9, seats=30, enrolled=1),
    dict(batch_code="DS-DEC-03", trainer="A", start="2026-12-07", end="2027-01-16", start_hour=21, seats=30, enrolled=1),
    dict(batch_code="DS-DEC-04", trainer="A", start="2026-12-07", end="2027-01-16", start_hour=9, seats=20, enrolled=25),
]
for data in bad_inputs:
    try:
        BatchSchedule(**data)
    except ValidationError as e:
        print(f"{data['batch_code']:<10} -> {e.errors()[0]['msg']}")

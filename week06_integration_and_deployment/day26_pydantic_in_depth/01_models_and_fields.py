"""Day 26 - Pydantic v2: models, fields, types and serialisation.

Pydantic turns "data from outside" (JSON, forms, CSV rows, env vars) into
typed Python objects, or explains exactly what is wrong with it.
"""
from datetime import date
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, ValidationError


class Track(str, Enum):
    data_science = "data-science"
    ml_engineering = "ml-engineering"


class Address(BaseModel):
    city: str
    pincode: str = Field(pattern=r"^\d{6}$")


class Learner(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=2, max_length=60)
    email: EmailStr
    track: Track
    level: Literal["beginner", "intermediate", "advanced"] = "beginner"
    joined: date
    score: float = Field(ge=0, le=100)
    skills: list[str] = Field(default_factory=list, max_length=10)
    address: Address | None = None  # nested model


# 1. Coercion: "88.5" becomes 88.5 and "2026-12-07" becomes a date
raw = {
    "name": "  Neha Kulkarni ",
    "email": "neha@example.com",
    "track": "data-science",
    "joined": "2026-12-07",
    "score": "88.5",
    "address": {"city": "Pune", "pincode": "411001"},
}
learner = Learner(**raw)
print("parsed      :", learner)
print("types       :", type(learner.joined).__name__, type(learner.score).__name__, learner.track)

# 2. Serialisation
print("model_dump  :", learner.model_dump(exclude_none=True))
print("json        :", learner.model_dump_json(include={"name", "score"}))

# 3. Parse straight from JSON text (what FastAPI does with a request body)
same = Learner.model_validate_json(learner.model_dump_json())
print("round trip equal:", same == learner)

# 4. Errors: every problem reported at once, with its location
try:
    Learner(name="A", email="not-an-email", track="devops", joined="yesterday", score=120,
            address={"city": "Pune", "pincode": "41"}, nickname="extra field")
except ValidationError as e:
    print(f"\n{e.error_count()} errors:")
    for err in e.errors():
        print(f"  {'.'.join(map(str, err['loc'])):<16} {err['msg']}")

# 5. The JSON Schema FastAPI publishes in /docs comes from here
print("\nschema properties:", list(Learner.model_json_schema()["properties"]))

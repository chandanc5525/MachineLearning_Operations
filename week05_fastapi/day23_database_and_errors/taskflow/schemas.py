from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Priority = Literal["low", "medium", "high"]


class TaskCreate(BaseModel):
    title: str = Field(..., min_length=3, max_length=100)
    priority: Priority = "medium"


class TaskUpdate(BaseModel):
    title: str | None = Field(None, min_length=3, max_length=100)
    priority: Priority | None = None
    done: bool | None = None


class TaskOut(BaseModel):
    # from_attributes lets Pydantic read SQLAlchemy objects (task.title), not just dicts
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    priority: Priority
    done: bool
    created_at: datetime

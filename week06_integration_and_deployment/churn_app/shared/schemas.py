"""The contract between the Streamlit UI and the FastAPI service.

Both apps import this one file. The UI validates a form with ChurnInput
before sending it; the API validates the same request again on arrival and
answers with PredictionOut, which the UI parses back into an object. If a
field changes here, both sides change together.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

Contract = Literal["month-to-month", "one-year", "two-year"]
InternetService = Literal["fiber", "dsl", "none"]
PaymentMethod = Literal["electronic-check", "credit-card", "bank-transfer", "mailed-check"]
YesNo = Literal["yes", "no"]
RiskBand = Literal["low", "medium", "high"]

FEATURE_ORDER = [
    "tenure_months", "monthly_charges", "support_calls", "senior_citizen",
    "contract", "internet_service", "payment_method", "paperless_billing",
]


class ChurnInput(BaseModel):
    """One customer, as the model needs it."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{
            "tenure_months": 5, "monthly_charges": 89.5, "support_calls": 3, "senior_citizen": False,
            "contract": "month-to-month", "internet_service": "fiber",
            "payment_method": "electronic-check", "paperless_billing": "yes",
        }]},
    )

    tenure_months: int = Field(..., ge=0, le=100, description="Months as a customer")
    monthly_charges: float = Field(..., gt=0, le=500, description="Current monthly bill")
    support_calls: int = Field(0, ge=0, le=50, description="Support calls in the last 6 months")
    senior_citizen: bool = False
    contract: Contract
    internet_service: InternetService
    payment_method: PaymentMethod
    paperless_billing: YesNo = "yes"

    @field_validator("contract", "internet_service", "payment_method", "paperless_billing", mode="before")
    @classmethod
    def normalise_text(cls, v):
        """Accept 'Month to Month', 'ELECTRONIC_CHECK' and similar spellings from CSVs and forms."""
        if isinstance(v, str):
            return v.strip().lower().replace("_", "-").replace(" ", "-")
        return v

    @model_validator(mode="after")
    def charges_need_a_service(self):
        if self.internet_service == "none" and self.monthly_charges > 80:
            raise ValueError("monthly_charges above 80 is not possible without an internet plan")
        return self

    def to_model_row(self) -> dict:
        """The exact row the scikit-learn pipeline expects."""
        row = self.model_dump()
        row["senior_citizen"] = int(row["senior_citizen"])
        return {k: row[k] for k in FEATURE_ORDER}


class PredictionOut(BaseModel):
    churn_probability: float = Field(..., ge=0, le=1)
    threshold: float = Field(..., ge=0, le=1)
    model_version: str

    @computed_field
    @property
    def will_churn(self) -> bool:
        return self.churn_probability >= self.threshold

    @computed_field
    @property
    def risk_band(self) -> RiskBand:
        p = self.churn_probability
        return "high" if p >= 0.6 else "medium" if p >= 0.35 else "low"


class BatchRow(PredictionOut):
    row: int = Field(..., ge=1, description="1-based row number in the uploaded file")
    customer_id: str | None = None


class BatchRowError(BaseModel):
    row: int
    errors: list[str]


class BatchPredictionOut(BaseModel):
    rows_received: int
    rows_scored: int
    predictions: list[BatchRow]
    errors: list[BatchRowError]


class ModelInfo(BaseModel):
    model_name: str
    version: str
    trained_on: str
    threshold: float
    metrics: dict[str, float]
    features: dict[str, list[str]]
    library_versions: dict[str, str] = {}


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"

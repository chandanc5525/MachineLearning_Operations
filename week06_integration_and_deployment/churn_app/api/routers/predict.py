import io

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from pydantic import ValidationError

from api.config import Settings, get_settings
from api.model_service import ChurnModel
from api.security import require_user
from shared.schemas import (BatchPredictionOut, BatchRow, BatchRowError, ChurnInput, ModelInfo,
                            PredictionOut)

router = APIRouter(tags=["predictions"], dependencies=[Depends(require_user)])


def get_model(request: Request) -> ChurnModel:
    """The model was loaded once at start-up (see lifespan in main.py)."""
    return request.app.state.model


@router.get("/model/info", response_model=ModelInfo)
def model_info(model: ChurnModel = Depends(get_model)):
    return model.info.model_copy(update={"threshold": model.threshold})


@router.post("/predict", response_model=PredictionOut)
def predict(customer: ChurnInput, model: ChurnModel = Depends(get_model)):
    # def, not async def: predict_proba is CPU work, so FastAPI runs it in a thread pool
    p = model.predict_proba([customer])[0]
    return PredictionOut(churn_probability=round(p, 4), threshold=model.threshold, model_version=model.version)


@router.post("/predict/batch", response_model=BatchPredictionOut)
async def predict_batch(file: UploadFile = File(..., description="CSV with one customer per row"),
                        model: ChurnModel = Depends(get_model), settings: Settings = Depends(get_settings)):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Please upload a .csv file")
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Could not read the file as CSV")
    if len(df) > settings.max_batch_rows:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"Max {settings.max_batch_rows} rows per file")

    ids = df["customer_id"].astype(str).tolist() if "customer_id" in df else [None] * len(df)
    fields = set(ChurnInput.model_fields)
    valid, positions, errors = [], [], []
    for i, record in enumerate(df.to_dict(orient="records"), start=1):
        record = {k: v for k, v in record.items() if k in fields and pd.notna(v)}
        try:
            valid.append(ChurnInput(**record))
            positions.append(i)
        except ValidationError as e:
            errors.append(BatchRowError(row=i, errors=[f"{'.'.join(map(str, x['loc'])) or 'row'}: {x['msg']}"
                                                       for x in e.errors()]))

    probs = model.predict_proba(valid) if valid else []
    preds = [BatchRow(row=r, customer_id=ids[r - 1], churn_probability=round(p, 4),
                      threshold=model.threshold, model_version=model.version) for r, p in zip(positions, probs)]
    return BatchPredictionOut(rows_received=len(df), rows_scored=len(preds), predictions=preds, errors=errors)

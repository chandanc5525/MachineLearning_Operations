# Day 26: Pydantic in depth

Handbook: Chapter 26

## Goal

Use Pydantic v2 fully: fields and types, coercion, nested models, serialisation, field and model validators, computed fields, settings from the environment, and `TypeAdapter`. Then write the shared schemas that both the API and the Streamlit app import.

## Files

| File | What it shows |
| --- | --- |
| `01_models_and_fields.py` | `Field` limits, `Enum`, `Literal`, `EmailStr`, nested models, `model_dump`, `model_validate_json`, error list, JSON Schema |
| `02_validators.py` | `field_validator` (before and after), `model_validator`, `computed_field` on a batch-schedule model |
| `03_settings_and_adapters.py` | `BaseSettings` with env prefix, `SecretStr`, start-up config errors; `TypeAdapter(list[Row])` |
| `../churn_app/shared/schemas.py` | The real thing: `ChurnInput`, `PredictionOut`, `BatchPredictionOut`, `ModelInfo` |
| `../churn_app/tests/test_schemas.py` | Tests for those schemas |

```bash
python week06_integration_and_deployment/day26_pydantic_in_depth/01_models_and_fields.py
cd week06_integration_and_deployment/churn_app && pytest tests/test_schemas.py
```

## Lab

Write `ChurnInput` and `PredictionOut` yourself before opening `shared/schemas.py`. You need 8 pytest cases that should pass or fail: valid input, each bad category, negative charges, an extra field, text normalisation (`"Month to Month"` → `"month-to-month"`), and the cross-field rule.

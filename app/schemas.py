from pydantic import BaseModel, Field

class FraudFeatures(BaseModel):
    f0: float
    f1: float
    f2: float
    f3: float
    f4: float
    f5: float
    f6: float
    f7: float
    f8: float
    f9: float
    f10: float
    f11: float
    f12: float
    f13: float
    f14: float
    f15: float
    f16: float
    f17: float
    f18: float
    f19: float

class ProbaResponse(BaseModel):
    probability: float = Field(..., ge=0, le=1)

class PredictResponse(BaseModel):
    is_fraud: int = Field(..., ge=0, le=1)
    probability: float = Field(..., ge=0, le=1)
    threshold: float = Field(..., ge=0, le=1)

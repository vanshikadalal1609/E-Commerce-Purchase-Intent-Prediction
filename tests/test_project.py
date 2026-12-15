import numpy as np
from src.data import FEATURE_COLUMNS,TARGET
from src.modeling import build_preprocessor,model_candidates,predict_session

def sample():
    return {"Administrative":1,"Administrative_Duration":10.0,"Informational":0,"Informational_Duration":0.0,"ProductRelated":5,"ProductRelated_Duration":100.0,"BounceRates":0.02,"ExitRates":0.04,"PageValues":0.0,"SpecialDay":0.0,"Month":"May","OperatingSystems":2,"Browser":2,"Region":1,"TrafficType":2,"VisitorType":"Returning_Visitor","Weekend":False}

def test_schema():
    assert len(FEATURE_COLUMNS)==17 and TARGET=="Revenue"

def test_candidate_models():
    assert len(model_candidates())==4

def test_preprocessor():
    assert build_preprocessor() is not None

def test_prediction_interface():
    class Fake:
        def predict_proba(self,x):
            assert list(x.columns)==FEATURE_COLUMNS
            return np.array([[0.75,0.25]])
    result=predict_session(Fake(),sample())
    assert 0.0<=result["probability"]<=1.0
    assert result["prediction"] is False

"""Regression checks using synthetic rows; no passenger dataset is required."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import joblib
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.base import clone
import Titanic_API as api
from titanic_features import TitanicPreprocessor, RAW_FEATURES, FEATURE_ORDER


def synthetic_rows(n=60):
    # Deliberately artificial test fixtures, not historical Titanic data.
    i=np.arange(n)
    return pd.DataFrame({"Pclass": i%3+1, "Age": 18.+i%35, "SibSp": i%3,
                         "Parch": i%2, "Fare": 10.+i%40, "Sex": np.where(i%2==0,"male","female"),
                         "Embarked": np.array(["C","Q","S"])[i%3],
                         "Title": np.array(["Mr","Mrs","Master","Miss","Rare"])[i%5]})


@pytest.fixture
def fitted():
    X=synthetic_rows(); y=np.arange(len(X))%2
    pipe=Pipeline([("preprocess", TitanicPreprocessor()), ("randomforestclassifier", RandomForestClassifier(n_estimators=200,max_depth=6,min_samples_split=10,min_samples_leaf=4,class_weight='balanced',random_state=42))])
    return pipe.fit(X,y)


def payload(sex="male", **kwargs):
    result={"Pclass":3,"Age":22.,"SibSp":1,"Parch":0,"Fare":7.25,"Sex":sex,"Embarked":"S","Title":"Mr"}
    result.update(kwargs)
    return result


def test_fixed_feature_order_and_sex_encoding(fitted):
    p=fitted.named_steps["preprocess"]
    x=pd.DataFrame([payload("male"),payload("female")]); out=p.transform(x)
    assert out.columns.tolist()==FEATURE_ORDER
    assert out.Sex_Encoded.tolist()==[0.,1.]
    assert out.filter(like="Embarked_").sum(axis=1).tolist()==[1.,1.]
    assert out.filter(like="Title_").sum(axis=1).tolist()==[1.,1.]


def test_name_title_and_api_title_equivalence(fitted):
    p=fitted.named_steps["preprocess"]
    raw=pd.DataFrame([payload(Title="Miss"),payload(Title="Rare")]); raw["Name"]=["Example, Mlle. Test","Example, Dr. Test"]
    pd.testing.assert_frame_equal(p.transform(raw.drop(columns="Title")),p.transform(raw.drop(columns="Name")))


def test_imputation_capping_and_no_refit(fitted):
    p=fitted.named_steps["preprocess"]
    original_bounds=p.bounds_.copy(); median=p.age_median_
    x=pd.DataFrame([payload(Age=np.nan,Fare=100000.,Embarked=None)])
    out=p.transform(x)
    assert np.isfinite(out.to_numpy()).all()
    assert out.Fare.iloc[0]==original_bounds["Fare"][1]
    assert p.bounds_==original_bounds and p.age_median_==median


def test_clone_and_cross_validation(fitted):
    X=synthetic_rows(); y=np.arange(len(X))%2
    scores=cross_val_score(clone(fitted),X,y,cv=3)
    assert len(scores)==3 and np.isfinite(scores).all()


def test_serialized_pipeline_api_consistency(fitted,tmp_path,monkeypatch):
    artifact=tmp_path/api.MODEL_FILENAME
    joblib.dump(fitted,artifact); monkeypatch.setattr(api,"find_model_file",lambda:artifact)
    with TestClient(api.app) as client:
        assert client.get('/health').json()['model_loaded'] is True
        assert client.get('/model-info').json()['features']==FEATURE_ORDER
        for person in [payload(),payload('female',Fare=10000.,Title='Miss')]:
            response=client.post('/predict',json=person)
            assert response.status_code==200, response.text
            actual=response.json(); raw=pd.DataFrame([person],columns=RAW_FEATURES)
            assert actual['prediction']==int(fitted.predict(raw)[0])
            assert actual['model_input']==fitted.named_steps['preprocess'].transform(raw).iloc[0].to_dict()
            assert abs(sum(actual['probabilities'].values())-1)<0.0002
        for invalid in [payload(Pclass=4),payload(Age=-1),payload(Fare=-1),payload(Sex='unknown')]:
            assert client.post('/predict',json=invalid).status_code==422


def test_missing_model(monkeypatch):
    def missing(): raise FileNotFoundError('not present')
    monkeypatch.setattr(api,'find_model_file',missing)
    with TestClient(api.app) as client:
        assert client.get('/health').json()['model_loaded'] is False
        assert client.post('/predict',json=payload()).status_code==503
        assert client.get('/model-info').status_code==503


def test_legacy_artifact_rejected(tmp_path,monkeypatch):
    artifact=tmp_path/api.MODEL_FILENAME
    joblib.dump(RandomForestClassifier(),artifact)
    monkeypatch.setattr(api,'find_model_file',lambda:artifact)
    with pytest.raises(ValueError, match='Legacy model'):
        api.load_model()

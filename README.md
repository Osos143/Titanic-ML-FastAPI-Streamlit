# Titanic Survival Prediction | FastAPI & Streamlit

An end-to-end educational machine learning application developed during the ITI Telco-Cloud professional diploma. It combines exploratory preprocessing, Random Forest classification, a serialized scikit-learn pipeline, a FastAPI inference service and an interactive Streamlit frontend.

The updated implementation preserves the original model configuration and UI while correcting training/inference consistency, validation leakage and portability issues.

## Architecture

```mermaid
flowchart TD
    A[Raw labeled Titanic data] --> B[Train/holdout split]
    B --> C[Training-only preprocessing + Random Forest]
    C --> D[Serialized fitted pipeline]
    B --> E[Independent holdout evaluation]
    D --> E
    F[Streamlit passenger form] --> G[FastAPI validated request]
    G --> D
    D --> H[Prediction and class probabilities]
    H --> F
```

## Files

| File | Purpose |
|---|---|
| `Titanic_preprocessed.ipynb` | Original exploratory analysis, restricted to the training partition; optional preview |
| `Titanic_ML_Model.ipynb` | Stratified split, pipeline training, five-fold training-set CV, holdout metrics, feature importance, model export |
| `titanic_features.py` | Shared train/inference transformer: title normalization, imputation, IQR clipping, fixed feature encoding |
| `Titanic_API.py` | Input validation, local model loading, prediction, health and metadata endpoints |
| `Titanic_UI.py` | Interactive frontend, presets, API health checks, prediction history and error handling |
| `tests/test_pipeline.py` | Synthetic-data regression tests, including actual FastAPI requests and serialized model consistency |
| `requirements.txt` | Runtime, notebook and test dependencies |

## Quick start

Use Python 3.11–3.13. From the repository root, create a virtual environment and install dependencies:

```sh
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

1. Obtain the original labeled dataset from your authorized source. The standard [Titanic competition training CSV](https://www.kaggle.com/competitions/titanic/data) has the expected columns; comply with its access and usage terms. Place the labeled CSV at `data/Titanic-Dataset.csv` (see [data instructions](data/README.md)). Do not use the unlabeled competition test CSV.
2. Start Jupyter with `jupyter notebook` from the repository root. Optionally run `Titanic_preprocessed.ipynb` to explore preprocessing. Run **all cells** of `Titanic_ML_Model.ipynb` to train, evaluate, and save `models/titanic_random_forest_pipeline.pkl`. The updated pipeline is incompatible with the original encoded-only model; retraining is required.
3. In one terminal with the same environment activated, run:

```sh
python -m uvicorn Titanic_API:app --reload
```

4. In a second terminal, run:

```sh
python -m streamlit run Titanic_UI.py
```

Open `http://127.0.0.1:8000/docs` for the API interface and `http://localhost:8501` for the UI. Both services are local development examples, not production deployments.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Model loading status |
| GET | `/model-info` | Classifier name, input feature order and labels |
| POST | `/predict` | Validated passenger prediction and class probabilities |

Example request (Swagger or a REST client):

```json
{
  "Pclass": 3,
  "Age": 22,
  "SibSp": 1,
  "Parch": 0,
  "Fare": 7.25,
  "Sex": "male",
  "Embarked": "S",
  "Title": "Mr"
}
```

The response includes the predicted class, class probabilities, maximum predicted probability (displayed as model confidence), and transformed model inputs. Invalid fields return HTTP 422; prediction without a loaded model returns HTTP 503. Probabilities are educational model outputs, not calibrated historical survival probabilities.

## Model and evaluation

The original Random Forest settings are retained: 200 estimators, maximum depth 6, minimum split size 10, minimum leaf size 4, balanced class weights, and random seed 42. The model uses a stratified 80/20 split and five-fold cross-validation **on the training partition only**. All learned preprocessing statistics are fitted inside the pipeline on each fold and stored with the final fitted classifier.

The corrected pipeline must be evaluated again on the original dataset. Previous accuracy figures are deliberately not quoted because the earlier preprocessing and validation procedure was different. The model is a classroom demonstration; it does not account for all historical factors or guarantee reliable individual predictions.

## Corrections and verification

- Corrected sex encoding to the original training convention: male = 0, female = 1.
- Moved title-median age imputation, fare/embarkation imputation, IQR capping, and fixed feature encoding into one fitted transformer shared by training and API inference.
- Removed the absolute Windows project path and excluded serialized model artifacts and data from version control.
- Kept the original interactive UI, with a clearer missing-model health check.

Run automated tests without the historical dataset:

```sh
python -m pytest -q
```

Seven regression tests passed locally, including encoding, clipping, no refitting on inference, title mapping, cross-validation, artifact loading and API consistency, invalid requests and missing/legacy model handling. Both notebooks' code cells also executed successfully with an artificial dataset in a temporary directory. **These checks do not establish real-data accuracy.** The original CSV and saved model were not supplied, and the Streamlit frontend was syntax-checked but not launched in the verification environment.

## Data, model artifacts and scope

The source dataset and model pickle are intentionally not redistributed. Regenerate the artifact locally with the same installed environment. Never load untrusted `joblib` or pickle artifacts. This repository is educational; it is not an operational passenger-risk or safety decision system.

## Author

Osama Eglal — Electronics and Communication Engineering; ITI Telco-Cloud professional diploma.

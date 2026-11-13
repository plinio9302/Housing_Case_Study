# House Price Prediction Web App

A full stack app: a Flask (Python) API serves machine learning house price predictions to a Next.js (React) frontend. It covers the whole path from trained model to API to user interface, on the Ames Housing dataset.

```
Browser  ──►  Next.js (port 3000)  ──/api/*──►  Flask (port 5001)  ──►  scikit-learn pipeline
  form          renders the form,                 validates input,        preprocessing + Ridge,
                proxies /api calls                returns JSON            predicts log(price)
```

## Results

| Metric (291 test houses the model never saw) | Value |
|---|---|
| R² | 0.918 |
| RMSE (root mean squared error) | $23,900 |
| MAE (mean absolute error) | $15,205 |
| Median absolute percentage error | 6.3% |
| Baseline RMSE (always predict the median price) | $84,484 |
| Coverage of the 90% prediction range | 89.7% |

The model uses 16 inputs a person can actually type into a form. The earlier notebook used 278 encoded columns and reached a test RMSE of $32,514 (on a different split, so the comparison is indicative only).

## Run it

Needs Python 3.10+ and Node.js 20.9+.

```bash
git clone https://github.com/plinio9302/Housing_Case_Study.git
cd Housing_Case_Study

# 1. Train the model (a few seconds). Writes ml/artifacts/model.joblib
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ml.train

# 2. Start the API on http://127.0.0.1:5001
python -m api.app

# 3. In a second terminal, start the frontend on http://localhost:3000
cd web
npm install
npm run dev
```

Run the API tests with `python -m pytest`.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Service status and loaded model |
| GET | `/api/schema` | Form definition: features, ranges, choices, example house |
| POST | `/api/predict` | Price estimate for one house |

```bash
curl -X POST http://127.0.0.1:5001/api/predict -H "Content-Type: application/json" -d '{
  "OverallQual": 5, "OverallCond": 5, "GrLivArea": 1362, "TotalBsmtSF": 796,
  "LotArea": 14115, "GarageCars": 2, "YearBuilt": 1993, "YearRemodAdd": 1995,
  "FullBath": 1, "HalfBath": 1, "BedroomAbvGr": 1, "Fireplaces": 0,
  "KitchenQual": "TA", "Neighborhood": "Mitchel", "BldgType": "1Fam", "CentralAir": "Y"
}'
```

```json
{"interval": {"high": 191621, "level": 0.9, "low": 133842}, "model": "ridge", "predicted_price": 161763}
```

Invalid input returns status 400 with one message per field, for example `{"error": "Invalid input.", "fields": {"GrLivArea": "Required."}}`.

## How the model is built

1. **Load** the data so the literal category "None" is not mistaken for a missing value.
2. **Filter** two things before any modeling: Morty's house (kept aside as an unseen example) and 4 houses above 4,000 sq ft, as the dataset author recommends.
3. **Split** 80/20 before any fitting.
4. **Compare** Ridge, LASSO and gradient boosting with 5 fold cross validation on the training set only. Scaling and encoding live inside the pipeline, so they are refit in every fold.
5. **Evaluate once** on the test set with the model cross validation picked (Ridge).
6. **Prediction range** from out of fold residuals in log space: the 90% range is the prediction multiplied by 0.83 and 1.18.
7. **Refit** on all rows and save the pipeline plus `model_meta.json`, which the API uses for validation and the frontend uses to build the form.

The target is log(price), so errors are relative: being off by $20,000 matters more on a $100,000 house than on a $500,000 one.

## What changed from the first version

The first notebook had several mistakes (data leakage, mis-read categories, an in-sample "prediction" for Morty, nothing saved for serving). Each one, with numbers and the fix, is in [docs/MISTAKES.md](docs/MISTAKES.md).

## Repository structure

```
ml/features.py              feature list shared by training and serving
ml/train.py                 trains, evaluates and saves the model
ml/artifacts/model_meta.json  schema, metrics, interval factors (model.joblib is rebuilt locally)
api/app.py                  Flask API with input validation
tests/test_api.py           API tests
web/                        Next.js frontend
docs/MISTAKES.md            review of the first version
housing.txt, Morty.txt      data
Housing_Case_Study.ipynb    original course case study (kept for reference)
House_Price_Case_Study.pdf  case study brief
```

## Limits

- Prices reflect Ames, Iowa between 2006 and 2010. This is a portfolio project, not a valuation tool.
- Inputs are restricted to the ranges seen in training; the API rejects anything outside them instead of extrapolating.

## Credits

Web app, model rebuild and API by Plinio Durango. The original case study notebook was written with Selina Katumba and Grace Tran. Data: De Cock (2011), [Ames, Iowa: Alternative to the Boston Housing Data](http://jse.amstat.org/v19n3/decock.pdf).

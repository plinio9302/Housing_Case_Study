# Review of the first version, and what the rebuild does instead

Files reviewed: `Housing_Case_Study.ipynb`, `myself.ipynb` (work in progress, not committed), `README.md`, `Morty.txt`.

## Modeling mistakes

| # | Mistake in the first version | Why it matters (with numbers) | Fix in the rebuild |
|---|---|---|---|
| 1 | **Data leakage.** `StandardScaler`, median imputation and `get_dummies` were fit on all 1,460 rows, then the data was split. | The 292 test rows influenced the means, standard deviations and columns the model trained with, so the test score is optimistic and not a fair estimate for new houses. | Split first. All preprocessing sits inside one scikit-learn `Pipeline`, refit inside every cross validation fold. |
| 2 | **"None" read as missing.** `pd.read_csv(..., na_values=['NA'])` keeps the pandas default list, which includes the text "None". | `MasVnrType` showed 872 missing values (59.7%). Only 8 are really missing; 864 houses simply have no masonry veneer. | `keep_default_na=False, na_values=['NA']` (already done correctly in `myself.ipynb`). |
| 3 | **Morty was in the training data.** `Morty.txt` is row Id 6 of `housing.txt`, and the "competitor estimate" of $143,000 is that row's own `SalePrice`. | The reported $139,408 (within 2.5%) was the model recalling a row it trained on, not a prediction. | Id 6 is removed before training. The honest out of sample prediction is $163,515 against $143,000 actual, a 14% miss, inside the 90% range of $135,292 to $193,697. |
| 4 | **Morty's missing categories encoded wrong.** `get_dummies` on a single row creates no column for NaN, then `reindex(fill_value=0)` zero fills. | In training, "no alley" was `Alley_None = 1`. For Morty it became 0 on every Alley column, which the model reads as the dropped category, a gravel alley. Same problem for `FireplaceQu`, read as "Excellent" although Morty has no fireplace. | One fitted `OneHotEncoder` handles training and serving identically. |
| 5 | **Hyperparameter on the edge of the grid.** `LassoCV` searched alpha from 0.001 to 100 and picked exactly 100. | The best value is outside the grid, so LASSO was under regularized: 192 of 278 columns kept, and a roof material held by 11 houses got a +$47,606 coefficient. It scored R² 0.734 while Ridge scored 0.862. | Wide grids checked against their edges. Ridge and LASSO now agree (CV RMSE $23,656 and $23,684), as they should on this data. |
| 6 | **Raw dollar target.** The notebook plotted log(SalePrice), noted it looked more normal, then modeled raw `SalePrice`. | Squared error on raw prices lets a few expensive houses dominate, and the residuals fan out with price. | `TransformedTargetRegressor` fits log(price) and returns dollars. |
| 7 | **Wrong fills for numeric gaps.** `LotFrontage` missing set to 0; `GarageYrBlt` missing set to 0. | 259 houses were told they have 0 ft of street frontage (the real minimum is 21). A garage year of 0 next to real values from 1900 to 2010 is an extreme outlier for a linear model. | The rebuild only uses features with no missing values, so nothing is invented. |
| 8 | **Model picked on the test set.** The "best" model was chosen by test R², then that same R² was reported. | Choosing with the test set makes the reported score optimistic. | Selection by cross validation on training data; the test set is used once. |
| 9 | **Invalid statistics.** p values from an OLS fit on features LASSO had already selected, and a prediction interval of ±1.96 × RMSE in raw dollars. | Selecting on the same data makes p values too small. The interval for Morty was $55,757 to $223,058, far too wide to be useful and the same width for every house. | No p values reported. The range comes from out of fold residuals in log space, so it scales with price; it covered 89.7% of test houses against a 90% target. |
| 10 | **Outliers ignored.** Four houses above 4,000 sq ft, two of them partial sales (5,642 sq ft sold for $160,000). | A handful of rows can pull linear coefficients. The dataset author recommends removing them. | Removed by a rule set before modeling; the API also rejects living area above the trained range. |
| 11 | **Numbers in the write up not backed by the model.** The renovation table ("+$8,000 to $15,000 for a kitchen") and the remark about a "negative R² in the original notebook" do not come from any cell output. | Readers cannot verify them. | Every number in the README is printed by `python -m ml.train` and stored in `ml/artifacts/model_meta.json`. |

## Engineering mistakes (why the notebook could not become an app)

| # | Mistake | Fix |
|---|---|---|
| 12 | Nothing was saved. The scaler, the column list and the model only existed in notebook memory. | `ml/train.py` saves one pipeline (`model.joblib`) and its schema (`model_meta.json`). |
| 13 | 278 input columns. No person can fill that form. | 16 understandable inputs. Test RMSE went from $32,514 to $23,900 (different splits, so indicative only). |
| 14 | Preprocessing for a new house was rewritten by hand (the Morty cells), separate from training. | Training and serving import the same `ml/features.py` and the same pipeline. |
| 15 | No input validation anywhere. | The API rejects missing fields, wrong types, unseen categories and values outside the training range, with one message per field. |
| 16 | No `requirements.txt`, no `.gitignore`, no tests; `.DS_Store` at risk of being committed. | All added; 16 API tests. |
| 17 | `myself.ipynb` is 4.3 MB because of stored outputs, has a cell with a `SyntaxError`, and `fillna(..., inplace=True)` as the last line of a cell. | Left untouched and uncommitted, since it is your work in progress. Clear outputs before committing it. |

## What the first version got right

Checking multicollinearity with VIF (variance inflation factor), comparing regularized models, fixing the R column names in `Morty.txt`, and, in `myself.ipynb`, checking whether each missing value means "feature absent" before filling it.

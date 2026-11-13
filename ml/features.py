"""Single source of truth for the features the app uses.

Both training (ml/train.py) and serving (api/app.py) import from here, so the
form, the validation and the model can never drift apart.
"""

TARGET = "SalePrice"
ID_COLUMN = "Id"

# The row in Morty.txt is house Id 6 of housing.txt. It is removed from
# the training data so it can be used as an honest, never-seen example.
MORTY_ID = 6

# De Cock (2011), the dataset author, recommends dropping houses above
# 4,000 sq ft of living area: 4 rows, two of them partial sales priced far
# below market. The API refuses inputs above this limit for the same reason.
MAX_LIVING_AREA = 4000

NUMERIC_FEATURES = {
    # name: (label shown in the form, unit)
    "OverallQual": ("Overall quality (1 = very poor, 10 = excellent)", "score"),
    "OverallCond": ("Overall condition (1 = very poor, 9 = excellent)", "score"),
    "GrLivArea": ("Living area above ground", "sq ft"),
    "TotalBsmtSF": ("Basement area (0 if none)", "sq ft"),
    "LotArea": ("Lot size", "sq ft"),
    "GarageCars": ("Garage capacity", "cars"),
    "YearBuilt": ("Year built", "year"),
    "YearRemodAdd": ("Year of last remodel (same as built if never)", "year"),
    "FullBath": ("Full bathrooms above ground", "count"),
    "HalfBath": ("Half bathrooms above ground", "count"),
    "BedroomAbvGr": ("Bedrooms above ground", "count"),
    "Fireplaces": ("Fireplaces", "count"),
}

# Skewed size features get a log transform inside the pipeline.
LOG_FEATURES = ["GrLivArea", "LotArea"]

# Ordered categories: encoded as 0, 1, 2, 3 so the model keeps the ordering.
ORDINAL_FEATURES = {
    "KitchenQual": ("Kitchen quality", ["Fa", "TA", "Gd", "Ex"]),
}

# Unordered categories: one hot encoded.
NOMINAL_FEATURES = {
    "Neighborhood": "Neighborhood",
    "BldgType": "Building type",
    "CentralAir": "Central air conditioning",
}

CHOICE_LABELS = {
    "KitchenQual": {"Fa": "Fair", "TA": "Typical", "Gd": "Good", "Ex": "Excellent"},
    "BldgType": {
        "1Fam": "Single family",
        "2fmCon": "Two family conversion",
        "Duplex": "Duplex",
        "TwnhsE": "Townhouse (end unit)",
        "Twnhs": "Townhouse (inside unit)",
    },
    "CentralAir": {"Y": "Yes", "N": "No"},
    "Neighborhood": {
        "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem", "BrDale": "Briardale",
        "BrkSide": "Brookside", "ClearCr": "Clear Creek", "CollgCr": "College Creek",
        "Crawfor": "Crawford", "Edwards": "Edwards", "Gilbert": "Gilbert",
        "IDOTRR": "Iowa DOT and Rail Road", "MeadowV": "Meadow Village", "Mitchel": "Mitchell",
        "NAmes": "North Ames", "NoRidge": "Northridge", "NPkVill": "Northpark Villa",
        "NridgHt": "Northridge Heights", "NWAmes": "Northwest Ames", "OldTown": "Old Town",
        "SWISU": "South and West of Iowa State University", "Sawyer": "Sawyer",
        "SawyerW": "Sawyer West", "Somerst": "Somerset", "StoneBr": "Stone Brook",
        "Timber": "Timberland", "Veenker": "Veenker",
    },
}

FEATURES = list(NUMERIC_FEATURES) + list(ORDINAL_FEATURES) + list(NOMINAL_FEATURES)

import pandas as pd
import joblib


# =========================================================
# 1. LOAD DATA
# =========================================================

def load_data(file_path):
    """
    Load the cleaned dataset created after:
    - merging the 3 original files
    - converting wide format to long format
    - handling missing values
    """

    df = pd.read_csv(file_path)

    return df


# =========================================================
# 2. DATE FEATURES
# =========================================================

def create_date_features(df):

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    df["day"] = df["date"].dt.day

    df["week"] = (
        df["date"]
        .dt.isocalendar()
        .week
        .astype(int)
    )

    df["month"] = df["date"].dt.month

    df["quarter"] = df["date"].dt.quarter

    df["year"] = df["date"].dt.year

    df["is_weekend"] = (
        df["date"]
        .dt.day_name()
        .isin(["Saturday", "Sunday"])
        .astype(int)
    )

    return df


# =========================================================
# 3. LAG FEATURES
# =========================================================

def create_lag_features(df):

    df = df.sort_values("date").reset_index(drop=True).copy()

    lags = [1, 7, 14, 28]

    for lag in lags:

        df[f"lag_{lag}"] = (
            df
            .groupby(["item_id", "store_id"])["sales"]
            .transform(
                lambda x: x.shift(lag)
            )
        )

    return df


# =========================================================
# 4. ROLLING FEATURES
# =========================================================

def create_rolling_features(df):

    rolling_windows = [7, 14, 28]

    for window in rolling_windows:

        # Rolling mean
        df[f"rolling_mean_{window}"] = (
            df
            .groupby(["item_id", "store_id"])["sales"]
            .transform(
                lambda x:
                x.shift(1)
                .rolling(window)
                .mean()
            )
        )

        # Rolling standard deviation
        df[f"rolling_std_{window}"] = (
            df
            .groupby(["item_id", "store_id"])["sales"]
            .transform(
                lambda x:
                x.shift(1)
                .rolling(window)
                .std()
            )
        )

    return df


# =========================================================
# 5. PRICE FEATURES
# =========================================================

def create_price_features(df):

    df = df.copy()

    # Percentage change in price
    df["price_change"] = (
        df
        .groupby(["item_id", "store_id"])["sell_price"]
        .transform(
            lambda x: x.pct_change()
        )
    )

    # Previous day's price
    df["price_lag_1"] = (
        df
        .groupby(["item_id", "store_id"])["sell_price"]
        .transform(
            lambda x: x.shift(1)
        )
    )

    return df


# =========================================================
# 6. LABEL ENCODING
# =========================================================

def encode_categorical_features(df):

    df = df.copy()

    encoders = joblib.load(
        "models/label_encoders.pkl"
    )

    categorical_columns = [
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
        "event_name_1",
        "event_type_1",
        "event_name_2",
        "event_type_2"
    ]

    for column in categorical_columns:

        df[column] = encoders[column].transform(
            df[column].astype(str)
        )

    return df


# =========================================================
# 7. PREPARE FINAL MODEL FEATURES
# =========================================================

def prepare_features(df):

    required_features = [
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
        "day",
        "wm_yr_wk",
        "wday",
        "month",
        "year",
        "event_name_1",
        "event_type_1",
        "event_name_2",
        "event_type_2",
        "snap_CA",
        "snap_TX",
        "snap_WI",
        "sell_price",
        "week",
        "quarter",
        "is_weekend",
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_14",
        "rolling_mean_28",
        "rolling_std_7",
        "rolling_std_14",
        "rolling_std_28",
        "price_change",
        "price_lag_1"
    ]

    X = df[required_features]

    return X
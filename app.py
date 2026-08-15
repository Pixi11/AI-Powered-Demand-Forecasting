# ============================================================
# AI-POWERED DEMAND FORECASTING & INVENTORY OPTIMIZATION
# app.py
# ============================================================

import warnings
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.exceptions import InconsistentVersionWarning


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Demand Forecast",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# 2. SUPPRESS MODEL VERSION WARNING
# ============================================================

warnings.filterwarnings(
    "ignore",
    category=InconsistentVersionWarning
)


# ============================================================
# 3. COLOR SYSTEM
#
# Only 3 main colors:
# White
# Navy
# Blue
# ============================================================

WHITE = "#FFFFFF"
NAVY = "#172B4D"
BLUE = "#2563EB"
TEXT = "#253858"
MUTED = "#6B778C"
BORDER = "#E5E7EB"
LIGHT_BLUE = "#EFF6FF"
GRID = "#EEF0F3"


# ============================================================
# 4. GLOBAL CSS
# ============================================================

st.markdown(
    f"""
    <style>

    /* =====================================================
       PAGE
       ===================================================== */

    .stApp {{
        background-color: {WHITE};
        color: {TEXT};
    }}

    .block-container {{
        max-width: 1180px;
        padding-top: 42px;
        padding-bottom: 70px;
    }}


    /* =====================================================
       HEADINGS
       ===================================================== */

    h1 {{
        color: {NAVY} !important;
        font-family: Georgia, "Times New Roman", serif !important;
        font-size: 46px !important;
        font-weight: 600 !important;
        letter-spacing: -1.2px !important;
        line-height: 1.1 !important;
    }}

    h2 {{
        color: {NAVY} !important;
        font-family: Georgia, "Times New Roman", serif !important;
        font-size: 29px !important;
        font-weight: 600 !important;
    }}

    h3 {{
        color: {NAVY} !important;
        font-size: 19px !important;
        font-weight: 650 !important;
    }}

    p {{
        color: {MUTED};
    }}


    /* =====================================================
       SECTION LABEL
       ===================================================== */

    .section-label {{
        color: {BLUE};
        font-size: 11px;
        font-weight: 750;
        letter-spacing: 1.8px;
        text-transform: uppercase;
        margin-top: 22px;
        margin-bottom: 8px;
    }}


    /* =====================================================
       INTRO
       ===================================================== */

    .intro {{
        max-width: 760px;
        color: {MUTED};
        font-size: 17px;
        line-height: 1.65;
        margin-bottom: 28px;
    }}


    /* =====================================================
       METRICS
       ===================================================== */

    div[data-testid="stMetric"] {{
        background-color: {WHITE};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 16px;
    }}

    div[data-testid="stMetricLabel"] {{
        color: {MUTED} !important;
    }}

    div[data-testid="stMetricValue"] {{
        color: {NAVY} !important;
    }}


    /* =====================================================
       BUTTON
       ===================================================== */

    .stButton > button {{
        width: 100%;
        min-height: 48px;
        background-color: {NAVY};
        color: #FFFFFF;
        border: 1px solid {NAVY};
        border-radius: 8px;
        font-weight: 650;
        font-size: 15px;
    }}

    .stButton > button:hover {{
        background-color: {BLUE};
        border-color: {BLUE};
        color: #FFFFFF;
    }}


    /* =====================================================
       SELECTBOX
       ===================================================== */

    div[data-baseweb="select"] > div {{
        background-color: {WHITE};
        border: 1px solid {BORDER};
        border-radius: 8px;
    }}


    /* =====================================================
       FILE UPLOADER
       ===================================================== */

    section[data-testid="stFileUploader"] {{
        background-color: {WHITE};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 10px;
    }}


    /* =====================================================
       EXPANDER
       ===================================================== */

    div[data-testid="stExpander"] {{
        background-color: {WHITE};
        border: 1px solid {BORDER};
        border-radius: 9px;
    }}


    /* =====================================================
       DIVIDER
       ===================================================== */

    hr {{
        border-color: {BORDER} !important;
    }}


    /* =====================================================
       SPINNER
       ===================================================== */

    div[data-testid="stSpinner"] {{
        color: {BLUE};
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 5. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT
    / "models"
    / "xgboost_sales_forecasting.pkl"
)

ENCODER_PATH = (
    ROOT
    / "models"
    / "label_encoders.pkl"
)


# ============================================================
# 6. REQUIRED COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "day",
    "sales",
    "date",
    "wm_yr_wk",
    "weekday",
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
    "sell_price"
]


# ============================================================
# 7. CATEGORICAL COLUMNS
# ============================================================

CATEGORICAL_COLUMNS = [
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


# ============================================================
# 8. FIND PRELOADED DATA
# ============================================================

def find_preloaded_data():

    possible_names = [
      "Sample_dataset.csv",
      "merged_cleaned_sales.csv",
      "sales_final.csv",
      "sales_feature_engineered.csv",
      "merged_sales.csv",
      "processed_sales.csv"
    ]

    locations = [
        ROOT,
        ROOT / "data",
        ROOT / "data" / "processed",
        ROOT / "processed",
        ROOT / "raw"
    ]

    # Search expected locations first

    for location in locations:

        if not location.exists():
            continue

        for filename in possible_names:

            candidate = location / filename

            if candidate.exists():
                return candidate

    # Recursive fallback

    for filename in possible_names:

        matches = list(
            ROOT.rglob(filename)
        )

        if matches:
            return matches[0]

    return None


# ============================================================
# 9. LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    return joblib.load(
        MODEL_PATH
    )


# ============================================================
# 10. LOAD ENCODERS
# ============================================================

@st.cache_resource
def load_encoders():

    return joblib.load(
        ENCODER_PATH
    )


# ============================================================
# 11. CHECK MODEL FILES
# ============================================================

if not MODEL_PATH.exists():

    st.error(
        "The XGBoost model was not found."
    )

    st.code(
        str(MODEL_PATH)
    )

    st.stop()


if not ENCODER_PATH.exists():

    st.error(
        "The label encoder file was not found."
    )

    st.code(
        str(ENCODER_PATH)
    )

    st.stop()


# ============================================================
# 12. LOAD MODEL + ENCODERS
# ============================================================

try:

    model = load_model()
    encoders = load_encoders()

except Exception as error:

    st.error(
        "Unable to load the saved model."
    )

    st.exception(error)

    st.stop()


# ============================================================
# 13. HEADER
# ============================================================

st.markdown(
    '<div class="section-label">Demand intelligence</div>',
    unsafe_allow_html=True
)

st.title(
    "Demand forecasting."
)

st.markdown(
    """
    <div class="intro">
        Estimate product demand from historical sales,
        time-series patterns and pricing signals.
        Select a product, store and historical date
        to generate a model-based demand estimate.
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 14. DATA SOURCE
# ============================================================

st.markdown(
    '<div class="section-label">01 · Data source</div>',
    unsafe_allow_html=True
)

st.header(
    "Choose your data"
)

source = st.radio(
    "Data source",
    [
        "Use preloaded data",
        "Upload CSV"
    ],
    horizontal=True,
    label_visibility="collapsed"
)


# ============================================================
# 15. PRELOADED DATA
# ============================================================

if source == "Use preloaded data":

    demo_path = find_preloaded_data()

    if demo_path is None:

        st.error(
            "No preloaded CSV was found."
        )

        st.info(
            "Place your prepared CSV inside "
            "`data/processed/`."
        )

        st.stop()

    try:

        df = pd.read_csv(
            demo_path
        )

        dataset_name = demo_path.name

    except Exception as error:

        st.error(
            "Unable to read the preloaded dataset."
        )

        st.exception(error)

        st.stop()


# ============================================================
# 16. UPLOAD DATA
# ============================================================

else:

    uploaded_file = st.file_uploader(
        "Upload your prepared CSV file",
        type=["csv"]
    )

    if uploaded_file is None:

        st.info(
            "Upload one prepared CSV file to continue."
        )

        st.stop()

    try:

        df = pd.read_csv(
            uploaded_file
        )

        dataset_name = uploaded_file.name

    except Exception as error:

        st.error(
            "Unable to read the uploaded CSV."
        )

        st.exception(error)

        st.stop()


# ============================================================
# 17. VALIDATE DATASET
# ============================================================

missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:

    st.error(
        "The selected file is missing required columns."
    )

    st.write(
        "Missing columns:"
    )

    st.code(
        "\n".join(
            missing_columns
        )
    )

    st.stop()


# ============================================================
# 18. PREPARE DATA
# ============================================================

df = df.copy()


# ------------------------------------------------------------
# DATE
# ------------------------------------------------------------

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)


if df["date"].isna().all():

    st.error(
        "The date column could not be converted."
    )

    st.stop()


# ------------------------------------------------------------
# CATEGORICAL VALUES
# ------------------------------------------------------------

for column in CATEGORICAL_COLUMNS:

    df[column] = (
        df[column]
        .fillna("No_Event")
        .astype(str)
    )


# ------------------------------------------------------------
# NUMERIC VALUES
# ------------------------------------------------------------

numeric_columns = [
    "sales",
    "sell_price",
    "snap_CA",
    "snap_TX",
    "snap_WI",
    "wm_yr_wk"
]

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# ------------------------------------------------------------
# DATE FEATURES
# ------------------------------------------------------------

df["day"] = (
    df["date"]
    .dt.day
)

df["month"] = (
    df["date"]
    .dt.month
)

df["year"] = (
    df["date"]
    .dt.year
)

df["wday"] = (
    df["date"]
    .dt.dayofweek
    + 1
)

df["week"] = (
    df["date"]
    .dt.isocalendar()
    .week
    .astype(int)
)

df["quarter"] = (
    df["date"]
    .dt.quarter
)

df["is_weekend"] = (
    df["date"]
    .dt.dayofweek
    .isin([5, 6])
    .astype(int)
)


# ------------------------------------------------------------
# PRICE
# ------------------------------------------------------------

df = (
    df
    .sort_values(
        [
            "item_id",
            "store_id",
            "date"
        ]
    )
    .reset_index(drop=True)
)


df["sell_price"] = (
    df
    .groupby(
        [
            "item_id",
            "store_id"
        ]
    )["sell_price"]
    .transform(
        lambda x:
        x.ffill().bfill()
    )
)


# ------------------------------------------------------------
# SNAP
# ------------------------------------------------------------

for column in [
    "snap_CA",
    "snap_TX",
    "snap_WI"
]:

    df[column] = (
        df[column]
        .fillna(0)
    )


# ============================================================
# 19. DATASET SUMMARY
# ============================================================

st.markdown(
    '<div class="section-label">Dataset</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)


with c1:

    st.metric(
        "Observations",
        f"{len(df):,}"
    )


with c2:

    st.metric(
        "Products",
        f"{df['item_id'].nunique():,}"
    )


with c3:

    st.metric(
        "Stores",
        f"{df['store_id'].nunique():,}"
    )


with c4:

    st.metric(
        "Columns",
        f"{len(df.columns):,}"
    )


st.caption(
    f"{dataset_name} · "
    f"{df['date'].min().strftime('%d %b %Y')} "
    f"— "
    f"{df['date'].max().strftime('%d %b %Y')}"
)


with st.expander(
    "Preview data"
):

    st.dataframe(
        df.head(20),
        use_container_width=True,
        hide_index=True
    )


st.divider()


# ============================================================
# 20. FORECAST SETUP
# ============================================================

st.markdown(
    '<div class="section-label">02 · Forecast setup</div>',
    unsafe_allow_html=True
)

st.header(
    "Select product and store"
)


left, right = st.columns(
    [0.8, 1.2],
    gap="large"
)


# ============================================================
# 21. PRODUCT / STORE SELECTION
# ============================================================

with left:

    products = sorted(
        df["item_id"]
        .dropna()
        .unique()
        .tolist()
    )


    selected_item = st.selectbox(
        "Product",
        products
    )


    product_data = df[
        df["item_id"]
        == selected_item
    ]


    stores = sorted(
        product_data["store_id"]
        .dropna()
        .unique()
        .tolist()
    )


    selected_store = st.selectbox(
        "Store",
        stores
    )


    history = df[
        (
            df["item_id"]
            == selected_item
        )
        &
        (
            df["store_id"]
            == selected_store
        )
    ].copy()


    history = (
        history
        .sort_values("date")
        .reset_index(drop=True)
    )


    if len(history) < 29:

        st.warning(
            "This product/store combination does not "
            "contain enough historical observations."
        )

        st.stop()


    valid_dates = (
        history
        .iloc[28:]["date"]
        .dt.date
        .tolist()
    )


    selected_date = st.selectbox(
        "Historical date to evaluate",
        valid_dates,
        index=len(valid_dates) - 1
    )


# ============================================================
# 22. SALES HISTORY CHART
# ============================================================

with right:

    st.subheader(
        "Recent sales"
    )


    recent = (
        history
        .tail(60)
        .copy()
    )


    sales_chart = (
        alt.Chart(
            recent
        )
        .mark_line(
            color=BLUE,
            strokeWidth=3
        )
        .encode(

            x=alt.X(
                "date:T",
                title="Date",
                axis=alt.Axis(
                    format="%d %b",
                    labelAngle=-35,
                    labelColor=TEXT,
                    titleColor=NAVY,
                    labelFontSize=11,
                    titleFontSize=13
                )
            ),

            y=alt.Y(
                "sales:Q",
                title="Units sold",
                axis=alt.Axis(
                    labelColor=TEXT,
                    titleColor=NAVY,
                    labelFontSize=11,
                    titleFontSize=13
                )
            ),

            tooltip=[
                alt.Tooltip(
                    "date:T",
                    title="Date",
                    format="%d %B %Y"
                ),

                alt.Tooltip(
                    "sales:Q",
                    title="Units sold",
                    format=".0f"
                )
            ]
        )
        .properties(
            height=330,
            title=alt.TitleParams(
                text="60-day sales history",
                color=NAVY,
                fontSize=18,
                anchor="start"
            )
        )
        .configure(
            background=WHITE
        )
        .configure_view(
            stroke=BORDER
        )
        .configure_axis(
            gridColor=GRID,
            domainColor=BORDER
        )
    )


    st.altair_chart(
        sales_chart,
        use_container_width=True
    )


    st.caption(
        "X-axis: Date  ·  Y-axis: Units sold"
    )


# ============================================================
# 23. FORECAST FUNCTION
# ============================================================

def generate_forecast(
    history_data,
    target_date
):

    work = history_data.copy()


    # --------------------------------------------------------
    # SORT
    # --------------------------------------------------------

    work = (
        work
        .sort_values("date")
        .reset_index(drop=True)
    )


    # --------------------------------------------------------
    # DATE FEATURES
    # --------------------------------------------------------

    work["day"] = (
        work["date"]
        .dt.day
    )

    work["month"] = (
        work["date"]
        .dt.month
    )

    work["year"] = (
        work["date"]
        .dt.year
    )

    work["wday"] = (
        work["date"]
        .dt.dayofweek
        + 1
    )

    work["week"] = (
        work["date"]
        .dt.isocalendar()
        .week
        .astype(int)
    )

    work["quarter"] = (
        work["date"]
        .dt.quarter
    )

    work["is_weekend"] = (
        work["date"]
        .dt.dayofweek
        .isin([5, 6])
        .astype(int)
    )


    # --------------------------------------------------------
    # LAG FEATURES
    # --------------------------------------------------------

    work["lag_1"] = (
        work["sales"]
        .shift(1)
    )

    work["lag_7"] = (
        work["sales"]
        .shift(7)
    )

    work["lag_14"] = (
        work["sales"]
        .shift(14)
    )

    work["lag_28"] = (
        work["sales"]
        .shift(28)
    )


    # --------------------------------------------------------
    # ROLLING FEATURES
    #
    # IMPORTANT:
    # shift(1) means current day's sales are NOT included.
    # --------------------------------------------------------

    previous_sales = (
        work["sales"]
        .shift(1)
    )


    work["rolling_mean_7"] = (
        previous_sales
        .rolling(
            window=7,
            min_periods=7
        )
        .mean()
    )


    work["rolling_mean_14"] = (
        previous_sales
        .rolling(
            window=14,
            min_periods=14
        )
        .mean()
    )


    work["rolling_mean_28"] = (
        previous_sales
        .rolling(
            window=28,
            min_periods=28
        )
        .mean()
    )


    work["rolling_std_7"] = (
        previous_sales
        .rolling(
            window=7,
            min_periods=7
        )
        .std()
    )


    work["rolling_std_14"] = (
        previous_sales
        .rolling(
            window=14,
            min_periods=14
        )
        .std()
    )


    work["rolling_std_28"] = (
        previous_sales
        .rolling(
            window=28,
            min_periods=28
        )
        .std()
    )


    # --------------------------------------------------------
    # PRICE FEATURES
    # --------------------------------------------------------

    work["sell_price"] = (
        work["sell_price"]
        .ffill()
        .bfill()
    )


    work["price_change"] = (
        work["sell_price"]
        .pct_change()
    )


    work["price_lag_1"] = (
        work["sell_price"]
        .shift(1)
    )


    # --------------------------------------------------------
    # SELECT TARGET ROW
    # --------------------------------------------------------

    target_date = pd.Timestamp(
        target_date
    )


    row = work[
        work["date"]
        == target_date
    ].copy()


    if row.empty:

        raise ValueError(
            "Selected date does not exist in the dataset."
        )


    # --------------------------------------------------------
    # MODEL FEATURE ORDER
    # --------------------------------------------------------

    if not hasattr(
        model,
        "feature_names_in_"
    ):

        raise ValueError(
            "The saved model does not contain feature names."
        )


    model_features = list(
        model.feature_names_in_
    )


    # --------------------------------------------------------
    # CHECK MISSING FEATURES
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in model_features
        if feature not in row.columns
    ]


    if missing_features:

        raise ValueError(
            "Missing model features: "
            + ", ".join(
                missing_features
            )
        )


    X = row[
        model_features
    ].copy()


    # --------------------------------------------------------
    # ENCODE CATEGORICAL VARIABLES
    # --------------------------------------------------------

    for column in CATEGORICAL_COLUMNS:

        if column not in X.columns:
            continue


        encoder = encoders.get(
            column
        )


        if encoder is None:

            raise ValueError(
                f"Encoder not found for {column}."
            )


        values = (
            X[column]
            .fillna("No_Event")
            .astype(str)
        )


        try:

            X[column] = (
                encoder
                .transform(values)
            )

        except ValueError as error:

            unknown_values = sorted(
                set(values)
                -
                set(
                    encoder.classes_
                )
            )


            raise ValueError(
                f"Unknown {column} value(s): "
                + ", ".join(
                    unknown_values[:10]
                )
            ) from error


    # --------------------------------------------------------
    # NUMERIC FEATURES
    # --------------------------------------------------------

    for column in X.columns:

        if column not in CATEGORICAL_COLUMNS:

            X[column] = pd.to_numeric(
                X[column],
                errors="coerce"
            )


    # --------------------------------------------------------
    # HANDLE MISSING NUMERIC VALUES
    #
    # We specifically expect the target row to have complete
    # lag/rolling features because the date starts at row 29.
    # --------------------------------------------------------

    missing_values = (
        X.isna()
        .sum()
    )


    missing_values = (
        missing_values[
            missing_values > 0
        ]
    )


    if not missing_values.empty:

        raise ValueError(
            "Model input contains missing values: "
            +
            ", ".join(
                missing_values.index.tolist()
            )
        )


    # --------------------------------------------------------
    # EXACT FEATURE ORDER
    # --------------------------------------------------------

    X = X[
        model_features
    ]


    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    prediction = model.predict(
        X
    )[0]


    prediction = float(
        prediction
    )


    # Demand cannot be negative

    prediction = max(
        0.0,
        prediction
    )


    actual = float(
        row["sales"].iloc[0]
    )


    error = abs(
        actual
        - prediction
    )


    return {
        "prediction": prediction,
        "actual": actual,
        "error": error,
        "features": X,
        "row": row,
        "model_features": model_features
    }


# ============================================================
# 24. FORECAST SECTION
# ============================================================

def forecast_area():

    st.markdown(
        '<div class="section-label">03 · Forecast</div>',
        unsafe_allow_html=True
    )

    run = st.button(
        "Run forecast",
        key="forecast_button",
        use_container_width=True
    )


    if not run:

        st.caption(
            "Select a date and run the forecasting model."
        )

        return


    # --------------------------------------------------------
    # LOADING INDICATOR
    #
    # This replaces the feeling of the whole page becoming
    # washed out.
    # --------------------------------------------------------

    with st.spinner(
        "Calculating demand..."
    ):

        try:

            result = generate_forecast(
                history,
                selected_date
            )

        except Exception as error:

            st.error(
                "Forecast generation failed."
            )

            st.exception(error)

            return


    # ========================================================
    # RESULT HEADER
    # ========================================================

    st.divider()

    st.header(
        "Forecast result"
    )


    st.caption(
        f"{selected_item} · "
        f"{selected_store} · "
        f"{pd.Timestamp(selected_date).strftime('%d %B %Y')}"
    )


    st.write("")


    # ========================================================
    # FORECAST VALUE
    # ========================================================

    result_left, result_right = st.columns(
        [0.9, 1.1],
        gap="large"
    )


    with result_left:

        # IMPORTANT:
        # st.html() is used instead of st.markdown()
        # so HTML tags are rendered instead of displayed.

        st.html(
            f"""
            <div style="
                background:#FFFFFF;
                border:1px solid #E5E7EB;
                border-left:5px solid #2563EB;
                border-radius:12px;
                padding:28px;
                min-height:170px;
                box-sizing:border-box;
            ">

                <div style="
                    color:#6B778C;
                    font-family:Arial, sans-serif;
                    font-size:12px;
                    font-weight:700;
                    letter-spacing:1.6px;
                    text-transform:uppercase;
                    margin-bottom:12px;
                ">
                    Predicted demand
                </div>

                <div style="
                    color:#172B4D;
                    font-family:Georgia, 'Times New Roman', serif;
                    font-size:54px;
                    font-weight:600;
                    line-height:1;
                ">
                    {result["prediction"]:.1f}
                </div>

                <div style="
                    color:#6B778C;
                    font-family:Arial, sans-serif;
                    font-size:14px;
                    margin-top:10px;
                ">
                    units
                </div>

            </div>
            """
        )


    # ========================================================
    # KEY TIME-SERIES SIGNALS
    # ========================================================

    with result_right:

        s1, s2, s3 = st.columns(3)


        feature_values = (
            result["features"]
        )


        with s1:

            st.metric(
                "Previous day",
                f"{feature_values['lag_1'].iloc[0]:.1f}"
            )


        with s2:

            st.metric(
                "7-day average",
                f"{feature_values['rolling_mean_7'].iloc[0]:.1f}"
            )


        with s3:

            st.metric(
                "28-day average",
                f"{feature_values['rolling_mean_28'].iloc[0]:.1f}"
            )


    # ========================================================
    # ACTUAL / PREDICTED / ERROR
    # ========================================================

    st.write("")

    st.subheader(
        "Model check"
    )


    m1, m2, m3 = st.columns(3)


    with m1:

        st.metric(
            "Actual sales",
            f"{result['actual']:.1f} units"
        )


    with m2:

        st.metric(
            "Predicted sales",
            f"{result['prediction']:.1f} units"
        )


    with m3:

        st.metric(
            "Absolute error",
            f"{result['error']:.1f} units"
        )


    # ========================================================
    # ACTUAL VS PREDICTED CHART
    # ========================================================

    comparison_df = pd.DataFrame(
        {
            "Measure": [
                "Actual sales",
                "Predicted sales"
            ],
            "Units": [
                result["actual"],
                result["prediction"]
            ]
        }
    )


    comparison_chart = (
        alt.Chart(
            comparison_df
        )
        .mark_bar(
            cornerRadiusTopLeft=7,
            cornerRadiusTopRight=7
        )
        .encode(

            x=alt.X(
                "Measure:N",
                title="Measure",
                axis=alt.Axis(
                    labelColor=TEXT,
                    titleColor=NAVY,
                    labelFontSize=12,
                    titleFontSize=13
                )
            ),

            y=alt.Y(
                "Units:Q",
                title="Units sold",
                axis=alt.Axis(
                    labelColor=TEXT,
                    titleColor=NAVY,
                    labelFontSize=11,
                    titleFontSize=13
                )
            ),

            color=alt.Color(
                "Measure:N",
                scale=alt.Scale(
                    domain=[
                        "Actual sales",
                        "Predicted sales"
                    ],
                    range=[
                        NAVY,
                        BLUE
                    ]
                ),
                legend=None
            ),

            tooltip=[
                alt.Tooltip(
                    "Measure:N",
                    title="Measure"
                ),

                alt.Tooltip(
                    "Units:Q",
                    title="Units sold",
                    format=".1f"
                )
            ]
        )
        .properties(
            height=320,

            title=alt.TitleParams(
                text="Actual vs predicted demand",
                color=NAVY,
                fontSize=18,
                anchor="start"
            )
        )
        .configure(
            background=WHITE
        )
        .configure_view(
            stroke=BORDER
        )
        .configure_axis(
            gridColor=GRID,
            domainColor=BORDER
        )
    )


    st.altair_chart(
        comparison_chart,
        use_container_width=True
    )


    st.caption(
        "X-axis: Measure  ·  Y-axis: Units sold"
    )


    # ========================================================
    # MODEL INPUTS
    # ========================================================

    with st.expander(
        "View model inputs"
    ):

        feature_display = (
            result["features"]
            .T
        )

        feature_display.columns = [
            "Value"
        ]

        st.dataframe(
            feature_display,
            use_container_width=True
        )


# ============================================================
# 25. USE STREAMLIT FRAGMENT WHEN AVAILABLE
#
# This prevents the entire page from appearing disabled /
# washed-out when the forecast button is pressed.
# ============================================================

if hasattr(
    st,
    "fragment"
):

    forecast_area = st.fragment(
        forecast_area
    )


forecast_area()


# ============================================================
# 26. FOOTER
# ============================================================

st.divider()

st.caption(
    "Demand Forecasting System · "
    "XGBoost · "
    "Time-series features · "
    "Pricing signals"
)
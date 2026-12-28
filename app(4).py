import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import joblib
import io

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Used Bike Resale Price Prediction",
    page_icon="🏍️",
    layout="wide"
)

st.title("🏍️ Used Bike Resale Price Prediction")
st.write(
    "Predict the resale price of a used bike using "
    "Linear Regression and Random Forest Regression."
)

st.markdown("---")


# --------------------------------------------------
# DATA CLEANING FUNCTION
# --------------------------------------------------
def clean_dataset(data):
    df = data.copy()

    # Standardize column names
    df.columns = [
        re.sub(r"[^a-z0-9]+", "_", str(col).lower()).strip("_")
        for col in df.columns
    ]

    # Common column-name alternatives
    aliases = {
        "bike_name": ["bike_name", "name", "model", "bike"],
        "price": ["price", "selling_price", "resale_price"],
        "city": ["city", "location"],
        "kms_driven": [
            "kms_driven", "km_driven", "kms", "kilometers_driven"
        ],
        "owner": ["owner", "ownership"],
        "age": ["age", "bike_age", "years_old"],
        "power": ["power", "engine_cc", "cc", "engine_capacity"]
    }

    rename_dict = {}
    for standard, possible_names in aliases.items():
        for name in possible_names:
            if name in df.columns:
                rename_dict[name] = standard
                break

    df.rename(columns=rename_dict, inplace=True)

    if "price" not in df.columns:
        raise ValueError(
            "Price column not found. Please use a column named "
            "'price', 'selling_price', or 'resale_price'."
        )

    # Convert numerical columns
    for col in ["price", "kms_driven", "age", "power"]:
        if col in df.columns:
            extracted = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.extract(r"([-+]?\d*\.?\d+)")[0]
            )
            df[col] = pd.to_numeric(extracted, errors="coerce")

    # Remove invalid prices and duplicates
    df.dropna(subset=["price"], inplace=True)
    df = df[df["price"] > 0]
    df.drop_duplicates(inplace=True)

    if df.empty:
        raise ValueError(
            "No valid rows remain after cleaning. Please check your dataset."
        )

    return df


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.header("📌 Project Information")
st.sidebar.write("**Group:** 14")
st.sidebar.write("**Domain:** Automobile")
st.sidebar.write("**ML Topic:** Regression")
st.sidebar.write("**Models:** Linear Regression, Random Forest")

st.sidebar.markdown("---")
st.sidebar.info("Upload a CSV dataset to train the prediction models.")


# --------------------------------------------------
# DATASET UPLOAD
# --------------------------------------------------
st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload your used-bike CSV dataset",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload a CSV dataset to start the project.")

    st.markdown("### Expected dataset columns")
    st.write(
        "The dataset should contain a price column. "
        "Other supported features include bike_name, city, "
        "kms_driven, owner, age and power."
    )
    st.stop()


# --------------------------------------------------
# LOAD AND CLEAN DATA
# --------------------------------------------------
try:
    raw_df = pd.read_csv(uploaded_file)
    df = clean_dataset(raw_df)

    st.success("Dataset uploaded and cleaned successfully!")

except Exception as error:
    st.error(f"Error: {error}")
    st.stop()


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------
st.header("2. Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", f"{df.shape[0]:,}")
col2.metric("Total Columns", df.shape[1])
col3.metric("Average Bike Price", f"₹{df['price'].mean():,.2f}")

st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

with st.expander("View statistical summary"):
    st.dataframe(df.describe(include="all"), use_container_width=True)


# --------------------------------------------------
# SELECT FEATURES
# --------------------------------------------------
st.header("3. Select Input Features")

possible_features = [
    "bike_name", "city", "kms_driven", "owner", "age", "power"
]

features = [col for col in possible_features if col in df.columns]

if not features:
    st.error(
        "No supported input features found. "
        "Please check the dataset column names."
    )
    st.stop()

X = df[features].copy()
y = df["price"].copy()

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_features = [
    col for col in features if col not in categorical_features
]

st.write("**Input Features:**", ", ".join(features))
st.write("**Target Variable:** price")

st.write("**Categorical Features:**", categorical_features)
st.write("**Numerical Features:**", numerical_features)


# --------------------------------------------------
# EXPLORATORY DATA ANALYSIS
# --------------------------------------------------
st.header("4. Exploratory Data Analysis")

st.subheader("Distribution of Used-Bike Prices")

fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(y, kde=True, ax=ax)
ax.set_title("Distribution of Used-Bike Prices")
ax.set_xlabel("Bike Price")
st.pyplot(fig)
plt.close(fig)

if "age" in df.columns:
    st.subheader("Bike Age vs Resale Price")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=df, x="age", y="price", ax=ax)
    ax.set_title("Bike Age vs Resale Price")
    st.pyplot(fig)
    plt.close(fig)

if "kms_driven" in df.columns:
    st.subheader("Kilometres Driven vs Resale Price")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=df, x="kms_driven", y="price", ax=ax)
    ax.set_title("Kilometres Driven vs Resale Price")
    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------
# TRAIN TEST SPLIT
# --------------------------------------------------
st.header("5. Train-Test Split")

if len(df) < 5:
    st.error("At least 5 valid rows are recommended for training.")
    st.stop()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

col1, col2 = st.columns(2)
col1.metric("Training Rows", len(X_train))
col2.metric("Testing Rows", len(X_test))


# --------------------------------------------------
# DATA PREPROCESSING
# --------------------------------------------------
st.header("6. Data Preprocessing")

transformers = []

if numerical_features:
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    transformers.append(
        ("num", numeric_pipeline, numerical_features)
    )

if categorical_features:
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers.append(
        ("cat", categorical_pipeline, categorical_features)
    )

preprocessor = ColumnTransformer(transformers=transformers)

st.write("Numerical data: Missing values handled using median imputation.")
st.write("Categorical data: Missing values handled using most-frequent imputation.")
st.write("Categorical columns are encoded using OneHotEncoder.")
st.write("Numerical columns are scaled using StandardScaler.")


# --------------------------------------------------
# TRAIN LINEAR REGRESSION
# --------------------------------------------------
st.header("7. Model Training")

with st.spinner("Training Linear Regression and Random Forest models..."):

    linear_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ])

    linear_model.fit(X_train, y_train)
    linear_predictions = linear_model.predict(X_test)

    # --------------------------------------------------
    # TRAIN RANDOM FOREST
    # --------------------------------------------------
    random_forest_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ))
    ])

    random_forest_model.fit(X_train, y_train)
    rf_predictions = random_forest_model.predict(X_test)

st.success("Both models trained successfully!")


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------
st.header("8. Model Evaluation and Comparison")

def evaluate_model(name, actual, predicted):
    return {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2 Score": r2_score(actual, predicted)
    }


results = pd.DataFrame([
    evaluate_model("Linear Regression", y_test, linear_predictions),
    evaluate_model("Random Forest", y_test, rf_predictions)
])

st.dataframe(
    results.style.format({
        "MAE": "{:,.2f}",
        "RMSE": "{:,.2f}",
        "R2 Score": "{:.4f}"
    }),
    use_container_width=True
)

best_model_name = results.loc[
    results["MAE"].idxmin(), "Model"
]

if best_model_name == "Linear Regression":
    best_model = linear_model
    best_predictions = linear_predictions
else:
    best_model = random_forest_model
    best_predictions = rf_predictions

st.success(f"Best Model (Lowest MAE): {best_model_name}")


# --------------------------------------------------
# ACTUAL VS PREDICTED GRAPH
# --------------------------------------------------
st.header("9. Actual vs Predicted Price")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(y_test, best_predictions, alpha=0.6)
ax.set_xlabel("Actual Bike Price")
ax.set_ylabel("Predicted Bike Price")
ax.set_title(f"Actual vs Predicted Prices - {best_model_name}")

st.pyplot(fig)
plt.close(fig)


# --------------------------------------------------
# SAMPLE PREDICTION
# --------------------------------------------------
st.header("10. Sample Bike Prediction")

sample_bike = X.iloc[[0]].copy()
sample_price = best_model.predict(sample_bike)[0]

st.write("Sample Bike Details")
st.dataframe(sample_bike, use_container_width=True)

st.metric(
    "Estimated Resale Price",
    f"₹{max(0, sample_price):,.2f}"
)


# --------------------------------------------------
# CUSTOM BIKE PREDICTION
# --------------------------------------------------
st.header("11. Predict Price of Your Bike")

st.write("Enter the bike details below to estimate its resale price.")

new_bike = {}

with st.form("bike_prediction_form"):

    input_columns = st.columns(2)

    for index, col in enumerate(features):
        with input_columns[index % 2]:

            if col in numerical_features:
                default_value = float(X[col].median())

                value = st.number_input(
                    f"Enter {col.replace('_', ' ').title()}",
                    value=default_value,
                    step=1.0,
                    key=f"input_{col}"
                )

                new_bike[col] = value

            else:
                mode_values = X[col].mode(dropna=True)

                default_value = (
                    str(mode_values.iloc[0])
                    if not mode_values.empty
                    else "Unknown"
                )

                value = st.text_input(
                    f"Enter {col.replace('_', ' ').title()}",
                    value=default_value,
                    key=f"input_{col}"
                )

                new_bike[col] = value

    predict_button = st.form_submit_button(
        "🔍 Predict Resale Price",
        use_container_width=True
    )

if predict_button:
    new_bike_df = pd.DataFrame([new_bike], columns=features)

    predicted_price = best_model.predict(new_bike_df)[0]

    st.success("Prediction completed successfully!")

    st.metric(
        "Estimated Used-Bike Resale Price",
        f"₹{max(0, predicted_price):,.2f}"
    )


# --------------------------------------------------
# DOWNLOAD TRAINED MODEL
# --------------------------------------------------
st.header("12. Download Trained Model")

model_buffer = io.BytesIO()
joblib.dump(best_model, model_buffer)
model_buffer.seek(0)

st.download_button(
    label="⬇️ Download Trained Model (.pkl)",
    data=model_buffer,
    file_name="used_bike_price_model.pkl",
    mime="application/octet-stream"
)

st.markdown("---")
st.success("PROJECT COMPLETED SUCCESSFULLY!")

st.caption(
    "Group 14 | Used Bike Resale Price Prediction | "
    "Machine Learning Regression Project"
)

# ==========================================================
# NUTRICLASS – END-TO-END SYSTEM (TRAIN + COMPARE + REAL-TIME + SQL)
# ==========================================================

import streamlit as st
import pandas as pd
import joblib
import mysql.connector

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# XGBoost (optional)
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# ==========================================================
# SQL CONNECTION
# ==========================================================

def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="NutriClass",
        password="Nutriclass",
        database="nutriclass_db"
    )


# ==========================================================
# SQL: LOG MODEL PERFORMANCE
# ==========================================================

def log_model_result(model_name, accuracy):
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS model_results (
            id INT AUTO_INCREMENT PRIMARY KEY,
            model_name VARCHAR(100),
            accuracy FLOAT,
            run_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cur.execute(
        "INSERT INTO model_results (model_name, accuracy) VALUES (%s, %s)",
        (model_name, accuracy)
    )

    conn.commit()
    cur.close()
    conn.close()


# ==========================================================
# SQL: LOG PREDICTION
# ==========================================================

def log_prediction(food_name, user_input, goal):
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS prediction_log (
            id INT AUTO_INCREMENT PRIMARY KEY,
            food_name VARCHAR(100),
            calories FLOAT,
            protein FLOAT,
            carbs FLOAT,
            fat FLOAT,
            sugar FLOAT,
            goal VARCHAR(50),
            predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cur.execute("""
        INSERT INTO prediction_log
        (food_name, calories, protein, carbs, fat, sugar, goal)
        VALUES (%s,%s,%s,%s,%s,%s,%s)
    """, (
        food_name,
        user_input.get("Calories", 0.0),
        user_input.get("Protein", 0.0),
        user_input.get("Carbohydrates", user_input.get("Carbs", 0.0)),
        user_input.get("Fat", 0.0),
        user_input.get("Sugar", 0.0),
        goal
    ))

    conn.commit()
    cur.close()
    conn.close()


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(page_title="NutriClass – Strict Diet System", layout="wide")
st.title("🥗 NutriClass – Strict Food Name Classification System")


# ==========================================================
# LOAD DATA
# ==========================================================

@st.cache_data
def load_data():
    df = pd.read_csv("Synthetic_food_dataset_imbalanced.csv")

    if "Carbs" in df.columns and "Carbohydrates" not in df.columns:
        df = df.rename(columns={"Carbs": "Carbohydrates"})

    return df

df = load_data()


# ==========================================================
# TARGET & FEATURES
# ==========================================================

TARGET_COL = "Food_Name"

FEATURE_COLUMNS = [
    col for col in df.columns
    if col not in ["Food_Name", "Meal_Type", "Preparation_Method"]
]

X = df[FEATURE_COLUMNS]
y = df[TARGET_COL]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)


# ==========================================================
# TRAIN MODELS
# ==========================================================

st.subheader("🧠 Model Selection & Training")

if st.button("🚀 Train & Compare Models"):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", probability=True),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42
        )

    results = []
    trained_models = {}

    for name, model in models.items():
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        acc = accuracy_score(y_test, preds)

        results.append({"Model": name, "Accuracy": acc})
        trained_models[name] = pipeline

        log_model_result(name, acc)

    results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)

    st.subheader("📊 Model Comparison")
    st.dataframe(results_df, use_container_width=True)

    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    joblib.dump(best_model, "best_food_classifier.pkl")
    joblib.dump(FEATURE_COLUMNS, "knn_features.pkl")
    joblib.dump(label_encoder, "food_label_encoder.pkl")

    st.success(f"🏆 Best Model Selected: {best_model_name}")
    st.success("✅ Model saved successfully")


# ==========================================================
# REAL-TIME PREDICTION
# ==========================================================

st.markdown("---")
st.subheader("⚡ Real-Time Strict Food Prediction")

try:
    model = joblib.load("best_food_classifier.pkl")
    FEATURES = joblib.load("knn_features.pkl")
    le = joblib.load("food_label_encoder.pkl")
except:
    st.warning("⚠️ Train models first")
    st.stop()


# ==========================================================
# USER GOALS
# ==========================================================

goal = st.selectbox(
    "Select Nutritional Goal",
    ["Custom", "High Protein", "Low Fat", "Low Sugar"]
)

goal_defaults = {
    "High Protein": {"Protein": 30.0, "Fat": 10.0, "Sugar": 5.0},
    "Low Fat": {"Protein": 15.0, "Fat": 5.0, "Sugar": 8.0},
    "Low Sugar": {"Protein": 15.0, "Fat": 12.0, "Sugar": 2.0},
}


# ==========================================================
# FILTERS (ONLY PLACE FOR VEG / GLUTEN)
# ==========================================================

meal_type = st.selectbox("Meal Type", ["Any"] + sorted(df["Meal_Type"].unique()))
prep_method = st.selectbox("Preparation Method", ["Any"] + sorted(df["Preparation_Method"].unique()))
is_vegan = st.selectbox("Is Vegan", ["Any", "Yes", "No"])
is_gluten = st.selectbox("Is Gluten Free", ["Any", "Yes", "No"])


# ==========================================================
# NUTRITION INPUT (CLEAN – NO BINARY FLAGS)
# ==========================================================

st.subheader("📊 Nutritional Metrics")

EXCLUDED_INPUTS = ["Is_Vegan", "Is_Gluten_Free"]

user_input = {}
cols = st.columns(3)

filtered_features = [f for f in FEATURES if f not in EXCLUDED_INPUTS]

for i, col in enumerate(filtered_features):
    default = goal_defaults.get(goal, {}).get(col, 0.0)
    with cols[i % 3]:
        user_input[col] = st.number_input(col, min_value=0.0, value=float(default))


# ==========================================================
# PREDICT
# ==========================================================

if st.button("🍽️ Predict Exact Allowed Food"):

    # Inject binary flags from filters
    user_input["Is_Vegan"] = 1 if is_vegan == "Yes" else 0
    user_input["Is_Gluten_Free"] = 1 if is_gluten == "Yes" else 0

    input_df = pd.DataFrame([user_input])[FEATURES]

    pred_class = model.predict(input_df)[0]
    food_name = le.inverse_transform([pred_class])[0]

    st.subheader("✅ Allowed Food (Strict Classification)")
    st.success(food_name)

    log_prediction(food_name, user_input, goal)


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")
st.caption("NutriClass | End-to-End Strict Diet Classification System")
st.caption("CHELLAPERUMAL")

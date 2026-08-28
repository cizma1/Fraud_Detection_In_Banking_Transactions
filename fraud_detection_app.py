import streamlit as st
import pandas as pd
import mysql.connector
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

st.set_page_config(page_title="Fraud Detection App", layout="wide")
st.title("Fraud Detection App")
 
def load_data_from_db():
    try:
        conn = mysql.connector.connect(
            host="localhost",
            port=3306,
            user="root",                 
            password="06062001Adi",    
            database="banktransactions"    
        )

        query = "SELECT * FROM bank_transaction_fraud_detection"  
        df = pd.read_sql(query, conn)
        conn.close()

        return df

    except mysql.connector.Error as err:
        st.error(f"Database error: {err}")
        st.stop()

df = load_data_from_db()

if "Is_Fraud" in df.columns:
    df["Transaction_Label"] = df["Is_Fraud"].map({
        0: "Legit",
        1: "Fraud"
    }) 

df["Amount_to_Balance_Ratio"] = df["Transaction_Amount"] / (df["Account_Balance"] + 1)

df["Is_Night_Transaction"] = df["Transaction_Time"].apply(
    lambda x: 1 if int(str(x).split(":")[0]) < 6 else 0
)

st.success("Data loaded from database")

st.subheader("Dataset Preview")
st.dataframe(df.head())

st.subheader("Basic Statistics")
st.write(df.describe())

st.subheader("Missing Values")
st.write(df.isnull().sum())

st.subheader("Fraud Percentage")
fraud_pct = df["Is_Fraud"].value_counts(normalize=True) * 100
st.write(fraud_pct)

st.subheader("Transaction Amount Distribution")

import matplotlib.pyplot as plt

fig, ax = plt.subplots()
df[df["Is_Fraud"] == 0]["Transaction_Amount"].hist(alpha=0.5, label="Non-Fraud")
df[df["Is_Fraud"] == 1]["Transaction_Amount"].hist(alpha=0.5, label="Fraud")
ax.legend()
st.pyplot(fig)

st.subheader("Account Balance Distribution")

fig, ax = plt.subplots()
df[df["Is_Fraud"] == 0]["Account_Balance"].hist(alpha=0.5, label="Non-Fraud")
df[df["Is_Fraud"] == 1]["Account_Balance"].hist(alpha=0.5, label="Fraud")
ax.legend()
st.pyplot(fig)

st.subheader("Fraud by Time")

df["Hour"] = df["Transaction_Time"].apply(lambda x: int(str(x).split(":")[0]))

fraud_by_hour = df.groupby("Hour")["Is_Fraud"].mean()

st.line_chart(fraud_by_hour)

st.subheader("Correlation Matrix")

import seaborn as sns

corr = df.corr(numeric_only=True)

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(corr, annot=False, cmap="coolwarm")
st.pyplot(fig)

df["High_Amount_Flag"] = (df["Transaction_Amount"] > 80000).astype(int)

df["Low_Balance_Flag"] = (df["Account_Balance"] < 20000).astype(int)

df["High_Ratio_Flag"] = (df["Amount_to_Balance_Ratio"] > 2).astype(int)

df["Large_Transaction_Flag"] = (
    df["Transaction_Amount"] > 90000
).astype(int)

df["Empty_Account_Flag"] = (
    (df["Account_Balance"] - df["Transaction_Amount"]) < 1000
).astype(int)

df["Round_Amount_Flag"] = (
    df["Transaction_Amount"] % 1000 == 0
).astype(int)

df["Night_High_Amount"] = (
    (df["Is_Night_Transaction"] == 1) &
    (df["Transaction_Amount"] > 70000)
).astype(int)

df["Risk_Score"] = (
    df["High_Amount_Flag"] +
    df["Low_Balance_Flag"] +
    df["High_Ratio_Flag"] +
    df["Large_Transaction_Flag"] +
    df["Empty_Account_Flag"] +
    df["Round_Amount_Flag"] +
    df["Night_High_Amount"]
)


st.subheader("Dataset Shape")
st.write(f"Rows: {df.shape[0]}")
st.write(f"Columns: {df.shape[1]}")

if "Is_Fraud" not in df.columns:
    st.error("Dataset must contain 'Is_Fraud'")
    st.stop()

st.subheader("Fraud Distribution")
st.bar_chart(df["Is_Fraud"].value_counts())

columns_to_drop = [
    "Customer_ID",
    "Customer_Name",
    "Transaction_ID",
    "Customer_Email",
    "Customer_Contact",
    "Transaction_Description",
    "Transaction_Location",
    "Merchant_ID",
    "Transaction_Label"
]

existing_cols = [col for col in columns_to_drop if col in df.columns]
df = df.drop(columns=existing_cols)

X = df.drop("Is_Fraud", axis=1)
y = df["Is_Fraud"]

if "Transaction_Date" in X.columns:
    X["Transaction_Date"] = X["Transaction_Date"].astype(str)

if "Transaction_Time" in X.columns:
    X["Transaction_Time"] = X["Transaction_Time"].astype(str)

categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

low_cardinality_cols = [col for col in categorical_cols if X[col].nunique() <= 20]

X = X[numeric_cols + low_cardinality_cols]
X = pd.get_dummies(X, columns=low_cardinality_cols, drop_first=True)

scaler = StandardScaler()

X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

st.subheader("Columns Used for Training")
st.write(X.columns.tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

before_smote = y_train.value_counts()

smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(X_train, y_train)

after_smote = y_train.value_counts()

st.subheader("Balanced Training Data")

balanced_counts = pd.Series(y_train).value_counts()
st.write(balanced_counts)

model_choice = st.selectbox(
    "Select Machine Learning Model",
    ["Logistic Regression", "Random Forest", "XGBoost"]
)

if model_choice == "Logistic Regression":

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )

elif model_choice == "Random Forest":

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight={0:1, 1:5},
        max_depth=10,
        random_state=42
    )

else:

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=2,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

model.fit(X_train, y_train)
y_probs = model.predict_proba(X_test)[:, 1]

st.subheader("Fraud Probability Statistics")
st.write(pd.Series(y_probs).describe())

threshold = st.slider(
    "Fraud Detection Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.45,
    step=0.05
)

y_pred = (y_probs > threshold).astype(int)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)

comparison_df = pd.DataFrame({
    "Model": [model_choice],
    "Accuracy": [round(accuracy, 4)],
    "Precision": [round(precision, 4)],
    "Recall": [round(recall, 4)],
    "Fraud Predictions": [int(sum(y_pred))]
})

cm = confusion_matrix(y_test, y_pred)

st.subheader("Model Metrics")

col1, col2, col3 = st.columns(3)
col1.metric("Accuracy", f"{accuracy:.4f}")
col2.metric("Precision", f"{precision:.4f}")
col3.metric("Recall", f"{recall:.4f}")

st.write("Fraud predictions:", int(sum(y_pred)))

st.subheader("Model Comparison")

st.dataframe(comparison_df)

st.subheader("Confusion Matrix")

cm_df = pd.DataFrame(
    cm,
    index=["Actual Legit", "Actual Fraud"],
    columns=["Predicted Legit", "Predicted Fraud"]
)

st.dataframe(cm_df)

if model_choice in ["Random Forest", "XGBoost"]:

    st.subheader("Feature Importance")

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).head(15)

    st.dataframe(importance_df)

    st.bar_chart(
        importance_df.set_index("Feature")
    )

st.subheader("Model Insight")
st.write("Higher recall is preferred in fraud detection to minimize undetected fraud cases.")

st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred, zero_division=0))
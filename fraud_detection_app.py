import streamlit as st
import pandas as pd
import mysql.connector

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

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

df["Amount_to_Balance_Ratio"] = df["Transaction_Amount"] / (df["Account_Balance"] + 1)

df["Is_Night_Transaction"] = df["Transaction_Time"].apply(
    lambda x: 1 if int(str(x).split(":")[0]) < 6 else 0
)

st.success("Data loaded from database")

st.subheader("Dataset Preview")
st.dataframe(df.head())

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
    "Merchant_ID"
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

st.subheader("Columns Used for Training")
st.write(X.columns.tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model_choice = st.selectbox(
    "Select Machine Learning Model",
    ["Logistic Regression", "Random Forest"]
)

if model_choice == "Logistic Regression":
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )
else:
    model = RandomForestClassifier(
        n_estimators=200,
        class_weight={0:1, 1:15},
        max_depth=10,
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
cm = confusion_matrix(y_test, y_pred)

st.subheader("Model Metrics")

col1, col2, col3 = st.columns(3)
col1.metric("Accuracy", f"{accuracy:.4f}")
col2.metric("Precision", f"{precision:.4f}")
col3.metric("Recall", f"{recall:.4f}")

st.write("Fraud predictions:", int(sum(y_pred)))

st.subheader("Confusion Matrix")

cm_df = pd.DataFrame(
    cm,
    index=["Actual Non-Fraud", "Actual Fraud"],
    columns=["Predicted Non-Fraud", "Predicted Fraud"]
)

st.dataframe(cm_df)

st.subheader("Model Insight")
st.write("Higher recall is preferred in fraud detection to minimize undetected fraud cases.")

st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred, zero_division=0))
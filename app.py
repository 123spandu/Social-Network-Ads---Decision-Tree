import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from math import log2

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Social Network Ads - Decision Tree",
    layout="wide",
    page_icon="📊"
)

# --------------------------------------------------
# CUSTOM CSS (Frontend Enhancement)
# --------------------------------------------------
st.markdown("""
<style>
.main-title {
    font-size: 42px;
    font-weight: 700;
    color: #2c3e50;
    text-align: center;
    margin-bottom: 10px;
}
.sub-title {
    font-size: 24px;
    color: #34495e;
    text-align: center;
    margin-bottom: 30px;
}
.card {
    padding: 25px;
    border-radius: 12px;
    background-color: #f8f9fa;
    box-shadow: 0px 6px 12px rgba(0,0,0,0.1);
    margin-bottom: 25px;
}
label {
    font-size: 18px !important;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD & PREPROCESS DATA
# --------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("Social_Network_Ads.csv")
    df.drop("User ID", axis=1, inplace=True)
    le = LabelEncoder()
    df["Gender"] = le.fit_transform(df["Gender"])
    return df, le

df, le = load_data()

# --------------------------------------------------
# TRAIN MODELS
# --------------------------------------------------
@st.cache_resource
def train_models(df):
    X = df.drop("Purchased", axis=1)
    y = df["Purchased"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    gini_model = DecisionTreeClassifier(
        criterion="gini", max_depth=3, random_state=42
    )
    entropy_model = DecisionTreeClassifier(
        criterion="entropy", max_depth=3, random_state=42
    )

    gini_model.fit(X_train, y_train)
    entropy_model.fit(X_train, y_train)

    return gini_model, entropy_model

gini_model, entropy_model = train_models(df)

# --------------------------------------------------
# ENTROPY FUNCTIONS
# --------------------------------------------------
def entropy(column):
    values, counts = np.unique(column, return_counts=True)
    ent = 0
    for c in counts:
        p = c / sum(counts)
        ent -= p * log2(p)
    return ent

def information_gain(data, feature, target):
    total_entropy = entropy(data[target])
    values, counts = np.unique(data[feature], return_counts=True)
    weighted_entropy = 0
    for v, c in zip(values, counts):
        subset = data[data[feature] == v]
        weighted_entropy += (c / sum(counts)) * entropy(subset[target])
    return total_entropy, weighted_entropy, total_entropy - weighted_entropy

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Prediction & Results", "Project Description & Analysis"]
)

# ==================================================
# PAGE 1: PREDICTION
# ==================================================
if page == "Prediction & Results":

    st.markdown('<div class="main-title">Purchase Prediction System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Enter user details to predict purchase behavior</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="card">', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
    with col2:
        age = st.slider("Age", 18, 60, 30)
    with col3:
        salary = st.number_input(
            "Estimated Salary",
            min_value=10000,
            max_value=200000,
            step=1000
        )

    gender_encoded = le.transform([gender])[0]

    if st.button("🔍 Predict Purchase"):
        input_data = np.array([[gender_encoded, age, salary]])
        prediction = gini_model.predict(input_data)
        if prediction[0] == 1:
            st.success("✅ User is likely to PURCHASE the product")
        else:
            st.error("❌ User is NOT likely to purchase the product")
    st.markdown('</div>', unsafe_allow_html=True)

# ==================================================
# PAGE 2: ANALYSIS
# ==================================================
else:

    st.markdown('<div class="main-title">Decision Tree Analysis</div>', unsafe_allow_html=True)

    # --------------------------------------------------
    # PROBLEM STATEMENT
    # --------------------------------------------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("1. Problem Statement")
    st.write("""
    Predict whether a user will purchase a product based on Gender, Age, 
    and Estimated Salary using Decision Tree classifiers.
    """)
    st.markdown('</div>', unsafe_allow_html=True)

    # --------------------------------------------------
    # DATASET PREVIEW
    # --------------------------------------------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("2. Dataset Overview")
    st.dataframe(df.head(), height=200)
    st.markdown('</div>', unsafe_allow_html=True)

    # --------------------------------------------------
    # EDA
    # --------------------------------------------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("3. Exploratory Data Analysis")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.boxplot(x="Purchased", y="Age", data=df, ax=ax)
        ax.set_title("Age vs Purchase", fontsize=14)
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.boxplot(x="Purchased", y="EstimatedSalary", data=df, ax=ax)
        ax.set_title("Salary vs Purchase", fontsize=14)
        st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.countplot(x="Gender", hue="Purchased", data=df, ax=ax)
    ax.set_title("Gender vs Purchase", fontsize=14)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

    # --------------------------------------------------
    # ENTROPY & INFORMATION GAIN
    # --------------------------------------------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("4. Entropy & Information Gain")

    entropy_results = []
    for feature in ["Gender", "Age", "EstimatedSalary"]:
        te, we, ig = information_gain(df, feature, "Purchased")
        entropy_results.append([feature, te, we, ig])

    entropy_df = pd.DataFrame(
        entropy_results,
        columns=["Feature", "Entropy", "Weighted Entropy", "Information Gain"]
    )
    st.dataframe(entropy_df, height=200)
    st.markdown('</div>', unsafe_allow_html=True)

    # --------------------------------------------------
    # DECISION TREES
    # --------------------------------------------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("5. Decision Tree (Entropy)")
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_tree(
        entropy_model,
        feature_names=["Gender", "Age", "EstimatedSalary"],
        class_names=["Not Purchased", "Purchased"],
        filled=True,
        fontsize=10
    )
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("6. Decision Tree (Gini Index)")
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_tree(
        gini_model,
        feature_names=["Gender", "Age", "EstimatedSalary"],
        class_names=["Not Purchased", "Purchased"],
        filled=True,
        fontsize=10
    )
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

    # --------------------------------------------------
    # FINAL INFERENCE
    # --------------------------------------------------
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("7. Final Inference")
    st.write("""
    - Age and Estimated Salary are the most influential attributes  
    - Both Entropy and Gini produce similar results  
    - Decision Trees provide clear interpretability  
    - Suitable for binary classification problems  
    """)
    st.markdown('</div>', unsafe_allow_html=True)

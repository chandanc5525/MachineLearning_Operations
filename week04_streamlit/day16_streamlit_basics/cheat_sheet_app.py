"""Day 16 lab - a model cheat sheet app.

Pick a model from the sidebar and see its core formula and one-line idea.
Run:  streamlit run week04_streamlit/day16_streamlit_basics/cheat_sheet_app.py
"""
import streamlit as st

MODELS = {
    "Linear regression": (
        r"\hat y = w^\top x + b,\qquad J(w)=\frac{1}{n}\sum_i (y_i-\hat y_i)^2",
        "Fit the line that minimises the average squared error.",
    ),
    "Ridge / Lasso": (
        r"J=\text{MSE}+\lambda\sum_j w_j^2 \quad\text{or}\quad J=\text{MSE}+\lambda\sum_j |w_j|",
        "Put a price on large weights to stop overfitting. Lasso can zero weights out.",
    ),
    "Logistic regression": (
        r"\hat p=\sigma(w^\top x+b),\qquad \sigma(z)=\frac{1}{1+e^{-z}}",
        "Turn a linear score into a probability and train with log-loss.",
    ),
    "K-Nearest Neighbours": (
        r"\hat y(x)=\arg\max_c \sum_{i\in N_k(x)} \mathbb{1}(y_i=c)",
        "Vote among the k closest training points. Always scale features first.",
    ),
    "Naive Bayes": (
        r"\hat y=\arg\max_c \log P(c)+\sum_j \log P(x_j\mid c)",
        "Bayes' theorem plus the assumption that features are independent given the class.",
    ),
    "SVM": (
        r"\min_{w,b}\ \tfrac12\lVert w\rVert^2 + C\sum_i \max(0,\,1-y_i(w^\top x_i+b))",
        "The widest possible margin between classes; kernels for curved boundaries.",
    ),
    "Decision tree": (
        r"IG(S,A)=H(S)-\sum_v \frac{|S_v|}{|S|}H(S_v)",
        "Ask the yes/no question that reduces impurity the most, then repeat.",
    ),
    "Random forest": (
        r"\hat f(x)=\frac{1}{B}\sum_{b=1}^{B} T_b(x)",
        "Many decorrelated trees on bootstrap samples, averaged.",
    ),
    "Gradient boosting": (
        r"F_m(x)=F_{m-1}(x)+\eta\, h_m(x)",
        "Each new tree fits the errors left by the trees before it.",
    ),
    "K-Means": (
        r"J=\sum_{k}\sum_{x_i\in C_k}\lVert x_i-\mu_k\rVert^2",
        "Assign points to the nearest centre, move centres to the mean, repeat.",
    ),
    "PCA": (
        r"\Sigma v_k=\lambda_k v_k,\qquad Z = X_c V_k",
        "Project onto the directions of largest variance.",
    ),
    "Neural network": (
        r"a^{[l]}=g\big(W^{[l]}a^{[l-1]}+b^{[l]}\big)",
        "Layers of logistic-regression-like units with non-linear activations.",
    ),
}

st.set_page_config(page_title="ML cheat sheet")
st.title("ML model cheat sheet")
choice = st.sidebar.radio("Model", list(MODELS))
formula, idea = MODELS[choice]
st.subheader(choice)
st.latex(formula)
st.info(idea)

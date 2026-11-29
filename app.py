"""Purchase-intention prototype: dataset overview, prediction and model training pages.

Run `python -m src.train` (and `python -m src.train_optuna`) once, then `streamlit run app.py`.
"""

import streamlit as st

st.set_page_config(page_title="Purchase intention", page_icon=":material/shopping_cart:", layout="wide")

page = st.navigation(
    [
        st.Page(
            "app_pages/overview.py",
            title="Dataset",
            icon=":material/table_chart:",
            help="The 200,000 sessions every model trains on: size, buyer rate, purchase rates and feature list.",
        ),
        st.Page(
            "app_pages/predict.py",
            title="Predict",
            icon=":material/shopping_cart:",
            help="Score one session with a trained model and see whether an offer is worth sending.",
        ),
        st.Page(
            "app_pages/models.py",
            title="Models",
            icon=":material/model_training:",
            help="How each workstream's models are built and tuned, with their test-set metrics.",
        ),
    ],
    position="top",
)
page.run()

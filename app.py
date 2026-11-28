import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Draw

from src.feature_engineering import (
    smiles_to_descriptors,
    get_feature_names
)


# ---------------------------------
# CONFIGURATION
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "solubility_model.pkl"

METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"


st.set_page_config(

    page_title="AI Drug Discovery",

    page_icon="🧬",

    layout="wide"

)


# ---------------------------------
# LOAD MODEL
# ---------------------------------

@st.cache_resource
def load_model():

    bundle = joblib.load(MODEL_PATH)

    return bundle


@st.cache_data
def load_metrics():

    with open(METRICS_PATH, "r") as file:

        return json.load(file)


# ---------------------------------
# HEADER
# ---------------------------------

st.title("AI-Based Drug Discovery")

st.markdown(
    """
    ### Molecular Property Prediction Platform

    Explore molecular structures and predict their
    aqueous solubility using Machine Learning.
    """
)

st.divider()


# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.title("About the Project")

st.sidebar.info(
    """
    This platform uses:

    - RDKit
    - Molecular Descriptors
    - Random Forest Regression
    - Scikit-learn
    - Streamlit

    Dataset: Delaney ESOL
    """
)

st.sidebar.caption(
    "Educational research prototype. "
    "Not intended for clinical decisions."
)


# ---------------------------------
# LOAD MODEL AND METRICS
# ---------------------------------

if not MODEL_PATH.exists():

    st.error(
        "Model not found. Run the training script first."
    )

    st.stop()


if not METRICS_PATH.exists():

    st.error(
        "Model metrics not found. Train the model first."
    )

    st.stop()


bundle = load_model()

model = bundle["model"]

metrics = load_metrics()


# ---------------------------------
# MODEL PERFORMANCE
# ---------------------------------

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "MAE",
    f"{metrics['MAE']:.3f}"
)

col2.metric(
    "RMSE",
    f"{metrics['RMSE']:.3f}"
)

col3.metric(
    "R² Score",
    f"{metrics['R2']:.3f}"
)

st.caption(
    "Metrics calculated on the held-out test dataset."
)

st.divider()


# ---------------------------------
# MOLECULE INPUT
# ---------------------------------

st.subheader("Molecular Analysis")

smiles = st.text_input(

    "Enter SMILES notation",

    value="CCO",

    help="Example: CCO represents ethanol."

)

predict_button = st.button(

    "Predict Molecular Properties",

    type="primary"

)


if predict_button:

    try:

        # Parse molecule

        molecule = Chem.MolFromSmiles(smiles)

        if molecule is None:

            st.error("Invalid SMILES notation.")

            st.stop()


        # Generate descriptors

        features = smiles_to_descriptors(smiles)

        # Model prediction

        prediction = model.predict(
            features.reshape(1, -1)
        )[0]


        # Display molecule

        st.subheader("Molecular Structure")

        image = Draw.MolToImage(
            molecule,
            size=(450, 350)
        )

        st.image(
            image,
            caption="2D Molecular Structure"
        )


        # Display prediction

        st.subheader("Predicted Solubility")

        st.metric(
            "Predicted logS (mol/L)",
            f"{prediction:.3f}"
        )

        if prediction > 0:

            interpretation = "Higher predicted aqueous solubility"

        elif prediction > -2:

            interpretation = "Moderate predicted aqueous solubility"

        else:

            interpretation = "Lower predicted aqueous solubility"


        st.info(interpretation)


        # Convert logS to mol/L

        predicted_molarity = 10 ** prediction

        st.write(
            f"Estimated solubility: "
            f"{predicted_molarity:.6g} mol/L"
        )


        # Molecular descriptors

        st.subheader("Molecular Descriptors")

        descriptor_names = get_feature_names()

        descriptor_df = pd.DataFrame({

            "Descriptor": descriptor_names,

            "Value": features

        })

        st.dataframe(
            descriptor_df,
            use_container_width=True,
            hide_index=True
        )


        # Molecular descriptor visualization

        st.subheader("Descriptor Visualization")

        selected_descriptors = [

            "MolWt",

            "MolLogP",

            "TPSA",

            "NumHDonors",

            "NumHAcceptors",

            "NumRotatableBonds"

        ]

        available = descriptor_df[
            descriptor_df["Descriptor"].isin(
                selected_descriptors
            )
        ]

        if not available.empty:

            fig = px.bar(

                available,

                x="Descriptor",

                y="Value",

                title="Selected Molecular Descriptors"

            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )


# ---------------------------------
# FEATURE IMPORTANCE
# ---------------------------------

st.divider()

st.subheader("Machine Learning Feature Importance")

try:

    forest = model.named_steps["regressor"]

    importances = forest.feature_importances_

    importance_df = pd.DataFrame({

        "Descriptor": bundle["feature_names"],

        "Importance": importances

    })

    importance_df = importance_df.sort_values(

        by="Importance",

        ascending=False

    ).head(15)

    fig = px.bar(

        importance_df.sort_values(
            "Importance",
            ascending=True
        ),

        x="Importance",

        y="Descriptor",

        orientation="h",

        title="Top 15 Molecular Descriptors"

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

except Exception as error:

    st.warning(
        f"Could not display feature importance: {error}"
    )


# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.caption(
    """
    AI-Based Drug Discovery | Molecular Property Prediction

    Built using Python, RDKit, Scikit-learn and Streamlit.

    Predictions are computational estimates and require
    experimental validation.
    """
)
from textwrap import dedent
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
    get_descriptor_names
)


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "solubility_model.pkl"

METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"

st.set_page_config(
    page_title="MoleculeIQ | AI Drug Discovery",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# PROFESSIONAL DARK THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(
            circle at 15% 5%,
            rgba(34, 211, 238, 0.10),
            transparent 30%
        ),
        radial-gradient(
            circle at 90% 30%,
            rgba(45, 212, 191, 0.07),
            transparent 28%
        ),
        linear-gradient(
            135deg,
            #07111F 0%,
            #0B1728 55%,
            #101D30 100%
        );

    color: #F1F5F9;
}

[data-testid="stHeader"] {
    background: rgba(7, 17, 31, 0.75);
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #0B1728,
        #101D30
    );

    border-right: 1px solid rgba(148, 163, 184, 0.12);
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

h1, h2, h3 {
    color: #F1F5F9 !important;
    letter-spacing: -0.5px;
}

p, label {
    color: #CBD5E1;
}

.hero {
    padding: 32px;
    border-radius: 20px;

    background: linear-gradient(
        120deg,
        rgba(17, 45, 68, 0.95),
        rgba(13, 34, 52, 0.85)
    );

    border: 1px solid rgba(34, 211, 238, 0.25);

    margin-bottom: 26px;
}

.hero h1 {
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    font-size: 15px;
    color: #AFC4D8;
}

.eyebrow {
    color: #22D3EE;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

[data-testid="stMetric"] {
    background: rgba(15, 35, 55, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.14);
    padding: 18px;
    border-radius: 15px;
}

[data-testid="stMetricValue"] {
    color: #22D3EE;
    font-weight: 750;
}

[data-testid="stMetricLabel"] {
    color: #94A3B8;
}

.stButton > button {
    background: linear-gradient(
        90deg,
        #0891B2,
        #0D9488
    );

    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 46px;
}

.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #06B6D4,
        #14B8A6
    );

    color: white;
    border: none;
}

[data-testid="stForm"] {
    background: rgba(15, 35, 55, 0.75);
    padding: 22px;
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 16px;
}

[data-testid="stDataFrame"] {
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
}

hr {
    border-color: rgba(148, 163, 184, 0.15);
}

.small-note {
    color: #94A3B8;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():

    with open(METRICS_PATH, "r") as file:
        return json.load(file)


if not MODEL_PATH.exists() or not METRICS_PATH.exists():

    st.error(
        "Model files are missing. "
        "Please train the model first."
    )

    st.stop()


bundle = load_model()

model = bundle["model"]

metrics = load_metrics()

test_metrics = metrics["test_metrics"]


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:#22D3EE'>MoleculeIQ</h2>",
        unsafe_allow_html=True
    )

    st.caption("AI-POWERED MOLECULAR RESEARCH")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Molecular Analyzer",
            "Model Intelligence",
            "About"
        ]
    )

    st.divider()

    st.markdown("### Technology")

    st.caption("RDKit")
    st.caption("Scikit-learn")
    st.caption("Extra Trees Regression")
    st.caption("Morgan Fingerprints")

    st.divider()

    st.markdown(
        "<p class='small-note'>"
        "Educational computational research platform."
        "</p>",
        unsafe_allow_html=True
    )


# ==========================================
# HEADER
# ==========================================


# ==========================================
# HEADER
# ==========================================

st.markdown(
    """
<div class="hero">
    <div class="eyebrow">
        COMPUTATIONAL CHEMISTRY • MACHINE LEARNING
    </div>
    <h1>MoleculeIQ</h1>
    <p>
        Intelligent molecular property analysis.
        Explore chemical structures, molecular descriptors
        and AI-driven aqueous solubility predictions.
    </p>
</div>
""",
    unsafe_allow_html=True
)


# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.subheader("Research Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Training molecules",
        metrics["training_samples"]
    )

    c2.metric(
        "Test molecules",
        metrics["testing_samples"]
    )

    c3.metric(
        "Unique scaffolds",
        metrics["unique_scaffolds"]
    )

    st.divider()

    st.subheader("Model Performance")

    a, b, c = st.columns(3)

    a.metric(
        "Test MAE",
        f"{test_metrics['MAE']:.3f}"
    )

    b.metric(
        "Test RMSE",
        f"{test_metrics['RMSE']:.3f}"
    )

    c.metric(
        "Test R²",
        f"{test_metrics['R2']:.3f}"
    )

    st.caption(
        "Evaluation uses a scaffold-based held-out test set."
    )

    st.divider()

    st.subheader("Model Architecture")

    st.markdown("""
    1. Chemical structure represented using SMILES.
    2. RDKit generates molecular descriptors.
    3. Morgan fingerprints encode molecular substructures.
    4. Optimized Extra Trees model predicts aqueous solubility.
    5. Performance is evaluated using scaffold-based testing.
    """)

    st.info(
        "Explore the Molecular Analyzer to submit a molecule."
    )


# ==========================================
# MOLECULAR ANALYZER
# ==========================================

elif page == "Molecular Analyzer":

    st.subheader("Molecular Analyzer")

    st.write(
        "Enter a valid SMILES representation to analyze a molecule."
    )

    with st.form("molecule_form"):

        smiles = st.text_input(
            "SMILES notation",
            value="CCO",
            placeholder="Enter chemical SMILES..."
        )

        submitted = st.form_submit_button(
            "Analyze Molecule",
            use_container_width=True
        )

    if submitted:

        try:

            molecule = Chem.MolFromSmiles(smiles)

            if molecule is None:

                st.error("Invalid molecular structure.")

                st.stop()

            features = smiles_to_descriptors(smiles)

            prediction = float(
                model.predict(
                    features.reshape(1, -1)
                )[0]
            )

            # Molecular structure

            st.divider()

            left, right = st.columns([1, 1])

            with left:

                st.markdown("### Molecular Structure")

                molecular_image = Draw.MolToImage(
                    molecule,
                    size=(450, 350)
                )

                st.image(
                    molecular_image,
                    use_container_width=True
                )

                st.caption(
                    "2D molecular structure generated using RDKit."
                )

            with right:

                st.markdown("### Solubility Prediction")

                st.metric(
                    "Predicted logS",
                    f"{prediction:.3f} mol/L (log scale)"
                )

                molarity = 10 ** prediction

                st.write(
                    f"Estimated molar solubility: "
                    f"{molarity:.5g} mol/L"
                )

                st.caption(
                    "This is a model estimate, not an experimental measurement."
                )

            st.divider()

            st.markdown("### Molecular Descriptors")

            descriptor_names = get_descriptor_names()

            descriptor_values = features[
                :len(descriptor_names)
            ]

            descriptor_df = pd.DataFrame({

                "Descriptor": descriptor_names,

                "Value": descriptor_values

            })

            descriptor_df = descriptor_df.dropna()

            st.dataframe(
                descriptor_df,
                use_container_width=True,
                hide_index=True
            )

            # Selected descriptors

            selected = [
                "MolWt",
                "MolLogP",
                "TPSA",
                "NumHDonors",
                "NumHAcceptors",
                "NumRotatableBonds"
            ]

            selected_df = descriptor_df[
                descriptor_df["Descriptor"].isin(selected)
            ]

            st.markdown("### Molecular Property Profile")

            if not selected_df.empty:

                fig = px.bar(
                    selected_df,
                    x="Descriptor",
                    y="Value",
                    title="Selected molecular descriptors"
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#E2E8F0"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        except Exception as error:

            st.error(f"Analysis failed: {error}")


# ==========================================
# MODEL INTELLIGENCE
# ==========================================

elif page == "Model Intelligence":

    st.subheader("Model Intelligence")

    st.write(
        "Performance and explainability information "
        "for the trained molecular prediction model."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "MAE",
        f"{test_metrics['MAE']:.3f}"
    )

    c2.metric(
        "RMSE",
        f"{test_metrics['RMSE']:.3f}"
    )

    c3.metric(
        "R²",
        f"{test_metrics['R2']:.3f}"
    )

    st.divider()

    st.markdown("### Model configuration")

    st.write(
        "Algorithm:",
        metrics["model_name"]
    )

    st.write(
        "Data splitting:",
        metrics["split_method"]
    )

    st.write(
        "Cross-validation MAE:",
        round(metrics["cross_validation_mae"], 4)
    )

    st.write(
        "Baseline test MAE:",
        round(metrics["baseline_metrics"]["MAE"], 4)
    )

    st.divider()

    st.markdown("### Most important molecular features")

    forest = model.named_steps["regressor"]

    importance_df = pd.DataFrame({

        "Feature": bundle["feature_names"],

        "Importance": forest.feature_importances_

    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    ).head(20)

    fig = px.bar(
        importance_df.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 20 model features"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E2E8F0"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Feature importance describes model reliance, "
        "not causal chemical effects."
    )


# ==========================================
# ABOUT
# ==========================================

elif page == "About":

    st.subheader("About MoleculeIQ")

    st.markdown("""
    MoleculeIQ is an educational computational chemistry
    platform combining molecular informatics and
    machine learning.

    **Research objective**

    Predict aqueous solubility from chemical structure.

    **Dataset**

    Delaney ESOL benchmark dataset.

    **Molecular representation**

    - RDKit 2D molecular descriptors
    - 2048-bit Morgan fingerprints
    - Radius 2

    **Prediction model**

    Optimized Extra Trees Regression.

    **Validation**

    Bemis-Murcko scaffold-based train/test split and
    scaffold-grouped cross-validation.
    """)

    st.warning(
        "Predictions are computational estimates. "
        "They do not establish drug efficacy, toxicity, "
        "safety or clinical suitability."
    )



# ==========================================
# PROFESSIONAL FOOTER
# ==========================================

st.html("""
<style>
.molecule-footer {
    margin-top: 55px;
    padding: 35px 20px;
    background: linear-gradient(135deg, #101D30, #07111F);
    border: 1px solid rgba(34, 211, 238, 0.25);
    border-radius: 18px;
    text-align: center;
    font-family: Arial, sans-serif;
}

.molecule-footer .brand {
    color: #22D3EE;
    font-size: 25px;
    font-weight: 800;
    letter-spacing: 3px;
}

.molecule-footer .tagline {
    color: #94A3B8;
    font-size: 11px;
    letter-spacing: 2px;
    margin-top: 10px;
}

.molecule-footer .line {
    width: 55px;
    height: 2px;
    background: #22D3EE;
    margin: 22px auto;
}

.molecule-footer .technology {
    color: #CBD5E1;
    font-size: 13px;
    line-height: 2;
}

.molecule-footer .description {
    color: #94A3B8;
    font-size: 12px;
    margin-top: 12px;
}

.molecule-footer .copyright {
    color: #64748B;
    font-size: 10px;
    margin-top: 25px;
    letter-spacing: 1px;
}
</style>

<div class="molecule-footer">

    <div class="brand">MOLECULEIQ</div>

    <div class="tagline">
        INTELLIGENT MOLECULAR RESEARCH
    </div>

    <div class="line"></div>

    <div class="technology">
        Python · RDKit · Scikit-learn · Streamlit
    </div>

    <div class="description">
        Exploring the intersection of Artificial Intelligence
        and Computational Chemistry.
    </div>

    <div class="copyright">
        EDUCATIONAL RESEARCH PROJECT · 2026
    </div>

</div>
""")

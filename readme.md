# AI-Based Drug Discovery

## Overview

An AI-powered molecular property prediction platform
using Machine Learning and cheminformatics.

The application predicts aqueous solubility (logS)
of chemical compounds from their SMILES notation.

## Technologies

- Python
- RDKit
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- Plotly

## Dataset

Delaney ESOL Dataset

Contains experimentally measured aqueous solubility
values for 1,128 chemical compounds.

## Machine Learning

Random Forest Regression.

Input:
Molecular descriptors generated using RDKit.

Output:
Predicted aqueous solubility (logS).

## Evaluation

- Mean Absolute Error
- Root Mean Squared Error
- R² Score

## Installation

Clone the repository.

Install dependencies:

pip install -r requirements.txt

Train the model:

python -m src.train_model

Run the application:

streamlit run app.py

## Disclaimer

This is an educational research project.
Predictions are computational estimates and are
not a substitute for experimental validation.
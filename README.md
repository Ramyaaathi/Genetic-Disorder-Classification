# Genetic Disorder Risk Classification System

## 1. Install
Install Python 3.10+ and Visual Studio Code. In VS Code, open this folder.

## 2. Dataset
Download the Kaggle dataset:
https://www.kaggle.com/datasets/aibuzz/predict-the-genetic-disorders-datasetof-genomes/data

Place the training CSV in `data/` and rename it:
`train_genetic_disorders.csv`

The dataset must include the target column `Genetic Disorder`.

## 3. Open terminal in VS Code
Terminal -> New Terminal.

Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Train
```bash
python train_model.py
```
The trained pipeline and evaluation files are saved in `models/`.

## 5. Run Streamlit
```bash
streamlit run app.py
```
Open the URL Streamlit displays, normally http://localhost:8501

## 6. Run Flask API (optional)
In a second terminal:
```bash
python api.py
```
The API runs at http://127.0.0.1:5000. Send POST JSON to `/predict`.

## Caution
This is an educational project and not a clinical diagnostic tool. Predictions are preliminary and must not be used for medical decisions.

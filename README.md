# Retail Late-Delivery Risk Dashboard

A Streamlit dashboard built on a late-delivery model trained on the Olist retail dataset. Using only information available when an order is placed, it classifies the risk of late delivery as **High**, **Medium** or **Low**.

> This tool supports decision-making and is not a precise forecast. The model's rolling AUC is approximately 0.70. The score is not a true probability; it expresses ranking only.

## Project structure
```
retail_late_delivery_app/
├── app.py              # Streamlit user interface (four tabs)
├── scoring.py          # scoring logic (reusable by a chatbot)
├── test_scoring.py     # short smoke test
├── requirements.txt
├── app_assets/         # model and small summary tables (exported from Azure)
└── README.md
```

## Local setup
1. Install Python 3.10 to 3.13 and open a terminal in this folder.
2. Install the dependencies: `python -m pip install -r requirements.txt`
3. Place the contents of the exported `app_assets` folder inside `app_assets/` (see below).
4. Run the smoke test: `python test_scoring.py`. The expected result is `ALL SMOKE TESTS PASSED`.
5. Start the dashboard: `python -m streamlit run app.py`

Keep the scikit-learn version identical to the one used for training (`1.7.2`, pinned in `requirements.txt`). A different version may cause warnings or errors when the model is loaded.

## Exporting app_assets from Azure
Run the following in a notebook cell, then download `retail_analytics_project/app_assets.zip` from JupyterLab:
```python
import shutil
shutil.make_archive("../app_assets", "zip", "../app_assets")
```
Extract the archive and copy its files into `app_assets/`.

## Free deployment (Streamlit Community Cloud)
1. Create a public GitHub repository and upload the files in this folder, including `app_assets/`.
2. Sign in at share.streamlit.io with GitHub, choose **Create app**, select the repository, the `main` branch and `app.py`, and deploy.
3. Never commit raw data, a `data/` folder, API keys or tokens. The files in `app_assets/` contain no order, customer or seller identifiers.

## Secrets
Do not write API keys or tokens in the code. In Streamlit Community Cloud, store them under **Settings, Secrets** and read them with `st.secrets["NAME"]`. For local use, place them in `.streamlit/secrets.toml`, which is listed in `.gitignore`.

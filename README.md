# Bangladesh Load Shedding Predictor

Streamlit app that estimates daily load shedding (total and by zone) for a chosen date.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Deploy
1. Create a GitHub repository and upload all files in this folder to its root.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Create an app, pick the repository and branch, set the main file to `app.py`, and deploy.

## Model
Extra Trees models using year, month, day of year, weekday, holiday category and Dhaka maximum
temperature. The target is the sum of the nine `*_load` columns. The model trains when the app
starts, so replacing the CSV (same name and columns) and restarting updates it.

## Limitations
Error is much larger on unseen years than on days mixed into the training period. Fuel supply and
plant outages drive load shedding and are not known from a date. Do not use for operational decisions.

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

DATA = Path(__file__).parent / "Bangladesh_Electricity_Dataset_2019_2026.csv"
TEMP = "Maximum Temperature in Dhaka was"

st.set_page_config(page_title="Bangladesh Load Shedding Predictor", page_icon="⚡")


@st.cache_data
def load_data():
    df = pd.read_csv(DATA, parse_dates=["Date"]).sort_values("Date")
    zones = [c for c in df.columns if c.endswith("_load")]
    df = df.dropna(subset=zones).reset_index(drop=True)
    df["total"] = df[zones].sum(axis=1)
    # Readings of 10 °C or less in Dhaka's daily maximum are treated as errors
    df["temp"] = df[TEMP].where(df[TEMP] > 10)
    df["temp"] = df["temp"].fillna(df["temp"].median())
    return df, zones


def features(dates, temps, holidays):
    d = pd.DatetimeIndex(dates)
    return pd.DataFrame({
        "year": d.year, "month": d.month, "day_of_year": d.dayofyear,
        "weekday": d.dayofweek, "holiday": holidays, "temp": temps,
    })


def fit(df, zones):
    X = features(df.Date, df.temp.values, df.Holiday_cat.values)
    args = dict(n_estimators=200, min_samples_leaf=5, random_state=0, n_jobs=-1)
    reg = ExtraTreesRegressor(**args).fit(X, df[zones])
    clf = ExtraTreesClassifier(**args).fit(X, df.total > 0)
    return reg, clf


@st.cache_resource
def train():
    return fit(*load_data())


def predict(reg, clf, X, last_date, date_list):
    """Dates after the training data are averaged over the four latest years,
    so that one partial year does not set the level for unseen months."""
    out, chance = reg.predict(X), clf.predict_proba(X)[:, list(clf.classes_).index(True)]
    future = np.array(pd.DatetimeIndex(date_list) > last_date)
    if future.any():
        runs = [X[future].assign(year=y) for y in range(last_date.year - 3, last_date.year + 1)]
        out[future] = np.mean([reg.predict(r) for r in runs], axis=0)
        chance[future] = np.mean(
            [clf.predict_proba(r)[:, list(clf.classes_).index(True)] for r in runs], axis=0)
    return out, chance


@st.cache_data
def backtest():
    """Train on earlier years only, then test on each later year."""
    df, zones = load_data()
    rows = []
    for year in range(2023, df.Date.dt.year.max() + 1):
        past, test = df[df.Date.dt.year < year], df[df.Date.dt.year == year]
        reg, clf = fit(past, zones)
        X = features(test.Date, test.temp.values, test.Holiday_cat.values)
        error = np.abs(predict(reg, clf, X, past.Date.max(), test.Date)[0].sum(axis=1)
                       - test.total.values).mean()
        rows.append({"Test year": str(year), "Average error (MW)": round(error),
                     "Actual average (MW)": round(test.total.mean())})
    return pd.DataFrame(rows)


df, zones = load_data()
reg, clf = train()
first, last = df.Date.min().date(), df.Date.max().date()

st.title("⚡ Bangladesh Load Shedding Predictor")
st.caption(f"Trained on daily records from {first:%d %b %Y} to {last:%d %b %Y}")

date = st.date_input("Date", value=max(dt.date.today(), first), min_value=first,
                     max_value=dt.date(last.year + 2, 12, 31))

# Typical temperature: all records within 7 days of this day of the year
gap = (df.Date.dt.dayofyear - date.timetuple().tm_yday).abs()
near = df[np.minimum(gap, 365 - gap) <= 7]
typical = round(float(near.temp.median()), 1)

temp = st.slider("Expected maximum temperature in Dhaka (°C)", 15.0, 43.0, typical, 0.1,
                 key=f"temp-{date}")
holiday_map = df.groupby("Holiday name").Holiday_cat.first().to_dict()
names = ["No Holiday"] + sorted(n for n in holiday_map if n != "No Holiday")
record = df[df.Date.dt.date == date]
default = record["Holiday name"].iloc[0] if len(record) else "No Holiday"
holiday = st.selectbox("Holiday", names, index=names.index(default), key=f"hol-{date}")

X = features([date], [temp], [holiday_map[holiday]])
estimate, chances = predict(reg, clf, X, df.Date.max(), [date])
by_zone = pd.Series(estimate[0], index=[z.replace("_load", "") for z in zones])
chance = chances[0]

a, b = st.columns(2)
a.metric("Estimated load shedding", f"{by_zone.sum():,.0f} MW")
b.metric("Chance of any load shedding", f"{chance:.0%}")

if date > last:
    st.warning("This date is after the data ends. Treat the result as a rough seasonal "
               "estimate: fuel shortages and plant outages are not known in advance.")
elif len(record):
    st.info(f"Recorded value for this date: {record.total.iloc[0]:,.0f} MW. The model was "
            "trained on this day, so this is not a test of accuracy.")

st.subheader("Estimate by zone (MW)")
st.bar_chart(by_zone.round(1))

st.subheader("Same time of year in earlier records")
history = near.groupby(near.Date.dt.year).total.mean().round()
history.index = history.index.astype(str)
st.bar_chart(history)
st.caption("Average recorded load shedding (MW) within 7 days of the selected calendar day.")

with st.expander("How accurate is this?"):
    st.write("Each year below was predicted using only the years before it. Actual "
             "temperatures were used, so real forecasts may be less accurate.")
    if st.button("Run accuracy test"):
        st.dataframe(backtest(), hide_index=True)

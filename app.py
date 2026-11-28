"""Interactive view of the frozen Telco churn and retention experiment."""

import csv
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st


DATA_DIR = Path(__file__).resolve().parent / "data"
CONDITION_NAMES = {"generic": "Generic", "basic": "Basic", "full": "Full"}
PROFILE_FIELDS = (
    "Contract", "tenure", "InternetService", "TechSupport", "OnlineSecurity",
    "PaymentMethod", "MonthlyCharges", "TotalCharges",
)


@st.cache_data
def load_data():
    with (DATA_DIR / "customers.csv").open(encoding="utf-8-sig", newline="") as file:
        customers = {row["customerID"]: row for row in csv.DictReader(file)}
    with (DATA_DIR / "recommendations.csv").open(encoding="utf-8-sig", newline="") as file:
        recommendations = {
            (row["customerID"], row["condition"], row["repeat"]): row["response"]
            for row in csv.DictReader(file)
        }
    if len(customers) != 150 or len(recommendations) != 1050:
        raise ValueError("Expected 150 customers and 1,050 saved recommendations.")
    for customer_id in customers:
        required = {(customer_id, "generic", "fixed")}
        required |= {(customer_id, condition, str(repeat))
                     for condition in ("basic", "full") for repeat in (1, 2, 3)}
        if not required.issubset(recommendations):
            raise ValueError(f"Missing recommendation for {customer_id}.")
    return customers, recommendations


def shap_figure(features):
    features = list(reversed(features))
    values = [float(item["contribution"]) for item in features]
    labels = [textwrap.fill(f'{item["feature"]}: {item["recorded_value"]}', 29)
              for item in features]
    colours = ["#c74767" if value > 0 else "#2876b9" for value in values]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "black",
                         "axes.labelcolor": "black", "xtick.color": "black",
                         "ytick.color": "black"})
    figure, ax = plt.subplots(figsize=(7.8, 3.9), dpi=120)
    ax.barh(range(len(values)), values, color=colours, height=0.65)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("Contribution to original forest score")
    ax.grid(axis="x", color="#e3e3e3", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    return figure


st.set_page_config(page_title="Telco churn and retention", layout="wide")
st.title("Customer churn and retention suggestions")
st.caption("Research prototype using 150 sampled test customers and saved recommendation outputs")

try:
    customers, recommendations = load_data()
except (OSError, ValueError) as error:
    st.error(f"The app data could not be loaded: {error}")
    st.stop()

bands = sorted({int(row["band"]) for row in customers.values()})
band_options = {"All customers": None}
band_options.update({f"{20 * band}–{20 * (band + 1)}%": band for band in bands})
left, right = st.columns([1, 2])
with left:
    chosen_band = st.selectbox("Calibrated risk interval", list(band_options))
with right:
    selected_band = band_options[chosen_band]
    available = sorted(
        (customer_id for customer_id, row in customers.items()
         if selected_band is None or int(row["band"]) == selected_band),
        key=lambda customer_id: float(customers[customer_id]["calibrated_probability"]),
        reverse=True,
    )
    default_customer = "4512-ZUIYL"
    default_index = available.index(default_customer) if default_customer in available else 0
    customer_id = st.selectbox("Customer ID", available, index=default_index)

customer = customers[customer_id]
calibrated = float(customer["calibrated_probability"])
st.metric("Calibrated churn probability", f"{calibrated:.1%}")

profile_column, explanation_column = st.columns([1, 1.5], gap="large")
with profile_column:
    st.subheader("Customer profile")
    for field in PROFILE_FIELDS:
        value = customer[field]
        if field in ("MonthlyCharges", "TotalCharges"):
            value = f"${float(value):,.2f}"
        st.write(f"**{field}**  {value}")
    with st.expander("All recorded attributes"):
        excluded = {"customerID", "band", "raw_forest_score",
                    "calibrated_probability", "top_five_json"}
        for field, value in customer.items():
            if field not in excluded:
                st.write(f"**{field}**  {value}")

with explanation_column:
    st.subheader("Leading SHAP contributions")
    figure = shap_figure(json.loads(customer["top_five_json"]))
    st.pyplot(figure, clear_figure=True)
    st.caption("Red raises the original forest score; blue lowers it. The probability above was calibrated separately.")

st.subheader("Retention suggestions for the same customer")
repeat = st.radio("Generated response", [1, 2, 3], horizontal=True)
columns = st.columns(3, gap="medium")
for column, condition in zip(columns, ("generic", "basic", "full")):
    response_repeat = "fixed" if condition == "generic" else str(repeat)
    with column:
        with st.container(border=True):
            st.markdown(f"#### {CONDITION_NAMES[condition]}")
            st.write(recommendations[(customer_id, condition, response_repeat)])

st.caption("Suggestions are saved experimental outputs. Selecting a customer does not make a new API request or establish the effect of an intervention.")

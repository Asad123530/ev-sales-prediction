"""EV Sales Intelligence Dashboard (Streamlit)
Run locally:  streamlit run app.py
Needs ev_sales_model.pkl and requirements.txt in the same repository folder.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

CURRENCY = "$"  # change if your revenue column is in another currency
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PALETTE = px.colors.qualitative.Set2

st.set_page_config(page_title="EV Sales Dashboard", page_icon="⚡", layout="wide")


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
@st.cache_resource
def load_bundle():
    path = Path(__file__).parent / "ev_sales_model.pkl"
    return joblib.load(path)


bundle = load_bundle()
M = bundle["models"]
FEATURES = bundle["features"]
FEATURES_REV = bundle["features_rev"]
OPT = bundle["cat_options"]
RANGES = bundle["num_ranges"]
TH = bundle["thresholds"]
METRICS = bundle["metrics"]
DATA = pd.DataFrame(bundle["data"])

DEMAND_MAP = {"Poor": "Low", "Average": "Medium", "Excellent": "High"}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def money(x):
    x = float(x)
    if abs(x) >= 1e9:
        return f"{CURRENCY}{x / 1e9:,.2f}B"
    if abs(x) >= 1e6:
        return f"{CURRENCY}{x / 1e6:,.2f}M"
    if abs(x) >= 1e3:
        return f"{CURRENCY}{x / 1e3:,.1f}K"
    return f"{CURRENCY}{x:,.0f}"


def predict_units(frame):
    return np.clip(M["units"].predict(frame[FEATURES]), 0, None)


def predict_revenue(frame):
    """frame must contain Units_Sold. The model predicts log(revenue)."""
    return np.exp(M["revenue"].predict(frame[FEATURES_REV]))


def predict_classes(frame):
    hl = M["highlow"]
    perf = M["performance"]
    return (
        hl.predict(frame[FEATURES])[0],
        dict(zip(hl.classes_, hl.predict_proba(frame[FEATURES])[0])),
        perf.predict(frame[FEATURES])[0],
        dict(zip(perf.classes_, perf.predict_proba(frame[FEATURES])[0])),
    )


def demand_from_units(units):
    if units <= TH["q33"]:
        return "Low"
    if units <= TH["q66"]:
        return "Medium"
    return "High"


def tidy(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch")


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.title("⚡ EV Sales")
page = st.sidebar.radio(
    "Navigate",
    ["📊 Dashboard", "🔮 Predict a Sale Record", "🌍 Region & Vehicle Estimate",
     "⚖️ Compare Brands & Regions", "🧪 Model Info"],
)

filtered = DATA
if page in ("📊 Dashboard", "⚖️ Compare Brands & Regions"):
    st.sidebar.markdown("---")
    st.sidebar.subheader("Filters")
    f_region = st.sidebar.multiselect("Region", OPT["Region"], default=OPT["Region"])
    f_brand = st.sidebar.multiselect("Brand", OPT["Brand"], default=OPT["Brand"])
    f_type = st.sidebar.multiselect("Vehicle type", OPT["Vehicle_Type"], default=OPT["Vehicle_Type"])
    f_seg = st.sidebar.multiselect("Customer segment", OPT["Customer_Segment"], default=OPT["Customer_Segment"])
    filtered = DATA[
        DATA["Region"].isin(f_region) & DATA["Brand"].isin(f_brand)
        & DATA["Vehicle_Type"].isin(f_type) & DATA["Customer_Segment"].isin(f_seg)
    ]


# ==========================================================================
# 1. DASHBOARD
# ==========================================================================
if page == "📊 Dashboard":
    st.title("📊 EV Sales Dashboard")

    if filtered.empty:
        st.warning("No records match the selected filters.")
        st.stop()

    total_units = filtered["Units_Sold"].sum()
    total_rev = filtered["Revenue"].sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total units sold", f"{total_units:,.0f}")
    c2.metric("Total revenue", money(total_rev))
    c3.metric("Average units / record", f"{filtered['Units_Sold'].mean():,.1f}")
    c4.metric("Average revenue / unit", money(total_rev / total_units))

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Sales records", f"{len(filtered):,}")
    c6.metric("Top brand (units)", filtered.groupby("Brand")["Units_Sold"].sum().idxmax())
    c7.metric("Top region (units)", filtered.groupby("Region")["Units_Sold"].sum().idxmax())
    c8.metric("Top vehicle type", filtered.groupby("Vehicle_Type")["Units_Sold"].sum().idxmax())

    st.markdown("### Trends")
    left, right = st.columns(2)
    monthly = filtered.groupby("Date", as_index=False).agg(Units=("Units_Sold", "sum"), Revenue=("Revenue", "sum"))
    with left:
        show(tidy(px.line(monthly, x="Date", y="Units", markers=True, title="Units sold per month")))
    with right:
        show(tidy(px.line(monthly, x="Date", y="Revenue", markers=True, title="Revenue per month",
                          color_discrete_sequence=["#EF553B"])))

    st.markdown("### Regions, brands and vehicles")
    left, right = st.columns(2)
    by_region = filtered.groupby("Region", as_index=False).agg(Units=("Units_Sold", "sum"), Revenue=("Revenue", "sum"))
    by_brand = filtered.groupby("Brand", as_index=False).agg(Units=("Units_Sold", "sum"), Revenue=("Revenue", "sum"))
    with left:
        show(tidy(px.bar(by_region.sort_values("Units"), x="Units", y="Region", orientation="h",
                         color="Region", title="Units sold by region", color_discrete_sequence=PALETTE)
                  .update_layout(showlegend=False)))
    with right:
        show(tidy(px.bar(by_brand.sort_values("Revenue"), x="Revenue", y="Brand", orientation="h",
                         color="Brand", title="Revenue by brand", color_discrete_sequence=PALETTE)
                  .update_layout(showlegend=False)))

    left, right = st.columns(2)
    by_type = filtered.groupby("Vehicle_Type", as_index=False)["Units_Sold"].sum()
    with left:
        show(tidy(px.pie(by_type, names="Vehicle_Type", values="Units_Sold", hole=0.45,
                         title="Share of units by vehicle type", color_discrete_sequence=PALETTE)))
    with right:
        by_seg = filtered.groupby("Customer_Segment", as_index=False)["Units_Sold"].mean()
        show(tidy(px.bar(by_seg.sort_values("Units_Sold"), x="Units_Sold", y="Customer_Segment",
                         orientation="h", title="Average units per record by customer segment",
                         color_discrete_sequence=["#636EFA"])))

    st.markdown("### Demand levels (High / Medium / Low)")
    d = filtered.copy()
    d["Demand"] = d["Units_Sold"].apply(demand_from_units)
    left, right = st.columns(2)
    with left:
        mix = d.groupby(["Region", "Demand"]).size().reset_index(name="Records")
        show(tidy(px.bar(mix, x="Region", y="Records", color="Demand", barmode="stack",
                         category_orders={"Demand": ["Low", "Medium", "High"]},
                         color_discrete_map={"Low": "#EF553B", "Medium": "#FECB52", "High": "#00CC96"},
                         title="Demand mix by region")))
    with right:
        show(tidy(px.scatter(filtered, x="Discount_Percentage", y="Units_Sold", color="Vehicle_Type",
                             hover_data=["Brand", "Model", "Region"], opacity=0.7,
                             title="Discount vs units sold", color_discrete_sequence=PALETTE)))

    with st.expander("View raw data"):
        st.dataframe(filtered.drop(columns=["Month"]), width="stretch")
        st.download_button("Download filtered data (CSV)",
                           filtered.drop(columns=["Month"]).to_csv(index=False).encode(),
                           "filtered_ev_sales.csv", "text/csv")


# ==========================================================================
# 2. PREDICT A SALE RECORD
# ==========================================================================
elif page == "🔮 Predict a Sale Record":
    st.title("🔮 Predict a Sale Record")
    st.caption("Describe a vehicle sale record. The app estimates units sold, revenue, "
               "High/Low sales, Poor/Average/Excellent performance and demand level.")

    with st.form("predict_form"):
        a, b, c = st.columns(3)
        region = a.selectbox("Region", OPT["Region"])
        brand = b.selectbox("Brand", OPT["Brand"])
        model = c.selectbox("Model", OPT["Model"])
        a, b, c = st.columns(3)
        vtype = a.selectbox("Vehicle type", OPT["Vehicle_Type"])
        segment = b.selectbox("Customer segment", OPT["Customer_Segment"])
        fast = c.selectbox("Fast charging option", OPT["Fast_Charging_Option"])
        a, b, c = st.columns(3)
        battery = a.slider("Battery capacity (kWh)", *RANGES["Battery_Capacity_kWh"], value=70)
        discount = b.slider("Discount (%)", *RANGES["Discount_Percentage"], value=9)
        month = c.selectbox("Month", range(1, 13), format_func=lambda m: MONTHS[m - 1])
        known = st.checkbox("I already know the units sold for this record (use it for the revenue estimate)")
        known_units = st.number_input("Units sold (only used if the box above is ticked)",
                                      min_value=1, max_value=100000, value=230, step=1)
        go = st.form_submit_button("Predict", type="primary")

    if go:
        row = pd.DataFrame([{
            "Region": region, "Brand": brand, "Model": model, "Vehicle_Type": vtype,
            "Customer_Segment": segment, "Fast_Charging_Option": fast,
            "Battery_Capacity_kWh": battery, "Discount_Percentage": discount, "Month": month,
        }])
        units = float(predict_units(row)[0])
        units_for_rev = float(known_units) if known else units
        row_rev = row.assign(Units_Sold=units_for_rev)
        revenue = float(predict_revenue(row_rev)[0])
        hl, hl_p, perf, perf_p = predict_classes(row)
        demand = DEMAND_MAP[perf]

        st.markdown("### Results")
        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Expected units sold", f"{units:,.0f}")
        r2.metric("Estimated revenue", money(revenue),
                  help="Based on the units you entered." if known else "Based on the predicted units.")
        r3.metric("High / Low sales", hl)
        r4.metric("Performance", perf)
        r5.metric("Demand level", demand)

        left, right = st.columns(2)
        with left:
            p = pd.DataFrame({"Class": list(hl_p.keys()), "Probability": list(hl_p.values())})
            show(tidy(px.bar(p, x="Class", y="Probability", range_y=[0, 1], text_auto=".0%",
                             title="High vs Low sales probability",
                             color_discrete_sequence=["#636EFA"]), 320))
        with right:
            order = ["Poor", "Average", "Excellent"]
            p = pd.DataFrame({"Class": order, "Probability": [perf_p[k] for k in order]})
            show(tidy(px.bar(p, x="Class", y="Probability", range_y=[0, 1], text_auto=".0%",
                             title="Poor / Average / Excellent probability",
                             color_discrete_sequence=["#00CC96"]), 320))

        st.info(
            f"**How labels are defined:** *Low* sales = at most {TH['median_units']:.0f} units, *High* = more. "
            f"*Poor* ≤ {TH['q33']:.0f} units, *Average* ≤ {TH['q66']:.0f}, *Excellent* above that. "
            "Demand: Poor → Low, Average → Medium, Excellent → High."
        )
        st.warning(
            "⚠️ In this dataset, units sold are almost unrelated to the input features, so the unit, "
            "High/Low and Poor/Average/Excellent predictions are barely better than guessing the average "
            "(see **Model Info**). The revenue estimate is reliable when it is based on real units sold."
        )


# ==========================================================================
# 3. REGION & VEHICLE ESTIMATE
# ==========================================================================
elif page == "🌍 Region & Vehicle Estimate":
    st.title("🌍 Expected Sales for a Region & Vehicle")
    st.caption("Pick a region and a vehicle. Other details (segment, battery, discount, month…) are "
               "averaged over the historical records.")

    a, b, c, d = st.columns(4)
    region = a.selectbox("Region", OPT["Region"])
    brand = b.selectbox("Brand", OPT["Brand"])
    model = c.selectbox("Model", OPT["Model"])
    vtype = d.selectbox("Vehicle type", OPT["Vehicle_Type"])

    scen = DATA.copy()
    scen["Region"], scen["Brand"], scen["Model"], scen["Vehicle_Type"] = region, brand, model, vtype
    scen["Units_Sold"] = predict_units(scen)
    exp_units = float(scen["Units_Sold"].mean())
    exp_rev = float(predict_revenue(scen).mean())
    demand = demand_from_units(exp_units)

    r1, r2, r3 = st.columns(3)
    r1.metric("Expected units per record", f"{exp_units:,.0f}")
    r2.metric("Expected revenue per record", money(exp_rev))
    r3.metric("Demand level", demand)

    hist = DATA[(DATA["Region"] == region) & (DATA["Brand"] == brand)]
    st.markdown("### What actually happened historically")
    if hist.empty:
        st.info(f"No historical records for {brand} in {region}.")
    else:
        h1, h2, h3 = st.columns(3)
        h1.metric(f"{brand} in {region}: records", len(hist))
        h2.metric("Average units / record", f"{hist['Units_Sold'].mean():,.0f}")
        h3.metric("Average revenue / record", money(hist["Revenue"].mean()))
        m = hist.groupby("Date", as_index=False)["Units_Sold"].mean()
        show(tidy(px.line(m, x="Date", y="Units_Sold", markers=True,
                          title=f"Average units per record by month — {brand}, {region}"), 320))

    reg_avg = DATA.groupby("Region", as_index=False)["Units_Sold"].mean()
    reg_avg["Highlight"] = np.where(reg_avg["Region"] == region, "Selected", "Other")
    show(tidy(px.bar(reg_avg, x="Region", y="Units_Sold", color="Highlight",
                     color_discrete_map={"Selected": "#EF553B", "Other": "#B0B7C3"},
                     title="Historical average units per record, by region"), 320))
    st.warning("⚠️ Region and vehicle explain very little of the variation in units sold in this "
               "dataset, so treat this estimate as close to the overall average.")


# ==========================================================================
# 4. COMPARE BRANDS & REGIONS
# ==========================================================================
elif page == "⚖️ Compare Brands & Regions":
    st.title("⚖️ Compare Brands & Regions")
    st.caption("Uses the filters in the sidebar.")
    if filtered.empty:
        st.warning("No records match the selected filters.")
        st.stop()

    metric = st.radio("Metric", ["Total units", "Total revenue", "Average units / record", "Average revenue / record"],
                      horizontal=True)
    col, agg = {
        "Total units": ("Units_Sold", "sum"),
        "Total revenue": ("Revenue", "sum"),
        "Average units / record": ("Units_Sold", "mean"),
        "Average revenue / record": ("Revenue", "mean"),
    }[metric]

    grid = filtered.groupby(["Brand", "Region"], as_index=False)[col].agg(agg)
    grid = grid.rename(columns={col: metric})

    left, right = st.columns(2)
    with left:
        show(tidy(px.bar(grid, x="Brand", y=metric, color="Region", barmode="group",
                         title=f"{metric}: brands across regions", color_discrete_sequence=PALETTE), 420))
    with right:
        pivot = grid.pivot(index="Brand", columns="Region", values=metric)
        show(tidy(px.imshow(pivot, aspect="auto", color_continuous_scale="Blues", text_auto=".3s",
                            title=f"{metric}: brand × region heatmap"), 420))

    left, right = st.columns(2)
    with left:
        tot = filtered.groupby("Brand", as_index=False)[col].agg(agg).rename(columns={col: metric})
        show(tidy(px.bar(tot.sort_values(metric), x=metric, y="Brand", orientation="h",
                         title=f"{metric} by brand", color="Brand", color_discrete_sequence=PALETTE)
                  .update_layout(showlegend=False)))
    with right:
        tot = filtered.groupby("Region", as_index=False)[col].agg(agg).rename(columns={col: metric})
        show(tidy(px.bar(tot.sort_values(metric), x=metric, y="Region", orientation="h",
                         title=f"{metric} by region", color="Region", color_discrete_sequence=PALETTE)
                  .update_layout(showlegend=False)))

    st.markdown("### Side-by-side summary")
    summary = filtered.groupby("Brand").agg(
        Records=("Units_Sold", "size"), Total_Units=("Units_Sold", "sum"),
        Avg_Units=("Units_Sold", "mean"), Total_Revenue=("Revenue", "sum"),
        Avg_Discount_Pct=("Discount_Percentage", "mean"),
    ).round(1).sort_values("Total_Units", ascending=False)
    st.dataframe(summary, width="stretch")


# ==========================================================================
# 5. MODEL INFO
# ==========================================================================
else:
    st.title("🧪 Model Info")
    st.caption("All numbers come from 5-fold cross-validation (the model is always tested on records it did not see).")

    u, r = METRICS["units"], METRICS["revenue"]
    st.markdown("### Regression models")
    st.dataframe(pd.DataFrame([
        {"Task": "Expected units sold", "Model": "Ridge regression", "R²": round(u["R2"], 3),
         "Avg. error (MAE)": f"{u['MAE']:.0f} units", "Error if you always guessed the average": f"{u['baseline_MAE']:.0f} units"},
        {"Task": "Estimated revenue (given units sold)", "Model": "Gradient boosting (log target)", "R²": round(r["R2"], 3),
         "Avg. error (MAE)": money(r["MAE"]), "Error if you always guessed the average": money(r["baseline_MAE"])},
    ]), width="stretch", hide_index=True)

    st.markdown("### Classification models")
    h, p = METRICS["highlow"], METRICS["performance"]
    st.dataframe(pd.DataFrame([
        {"Task": "High vs Low sales", "Model": "Logistic regression", "Accuracy": f"{h['accuracy']:.1%}",
         "Accuracy of guessing the most common class": f"{h['baseline_accuracy']:.1%}"},
        {"Task": "Poor / Average / Excellent", "Model": "Logistic regression", "Accuracy": f"{p['accuracy']:.1%}",
         "Accuracy of guessing the most common class": f"{p['baseline_accuracy']:.1%}"},
    ]), width="stretch", hide_index=True)

    st.markdown("### How to read this")
    st.markdown(
        f"- **Revenue** is predicted well (R² ≈ {r['R2']:.2f}) because it is mostly *units sold × price*, and price "
        "follows battery size, discount and vehicle details.\n"
        f"- **Units sold** (and therefore High/Low and Poor/Average/Excellent) is **not predictable** from the columns "
        f"in this dataset: R² ≈ {u['R2']:.2f} and the classifiers are only slightly above chance. The models are "
        "deliberately heavily regularised so they return sensible, near-average values rather than noise.\n"
        "- Adding columns that really drive demand (price, marketing spend, charging stations, incentives, "
        "competitor activity, seasonality) is the way to improve these predictions."
    )
    st.dataframe(pd.DataFrame({"Threshold": ["High/Low split (median units)", "Poor ≤", "Average ≤"],
                               "Units": [TH["median_units"], TH["q33"], TH["q66"]]}).round(0),
                 width="stretch", hide_index=True)

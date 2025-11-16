import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

# Page Setup
st.set_page_config(
    page_title="Demand Forecasting Dashboard",
    layout="wide",
    page_icon="📈"
)

# Custom CSS for Colors + Animation
st.markdown("""
<style>
/* Page background */
body {
    background-color: #f7f9fc;
}

/* Header */
h1 {
    color: #2b4eff;
    text-shadow: 0px 0px 2px #9cb3ff;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #2447f5;
    font-weight: bold;
}

.stTabs [data-baseweb="tab"]:hover {
    background-color: #edf1ff;
}

/* KPI boxes */
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.08);
    text-align: center;
    transition: 0.3s ease;
}
.metric-card:hover {
    transform: scale(1.03);
}

/* Table border */
.dataframe {
    border-radius: 10px;
}

/* Download button */
.stDownloadButton>button {
    background-color: #2b4eff;
    color: white;
    border-radius: 10px;
}
.stDownloadButton>button:hover {
    background-color: #1e36c0;
}

/* Fade-in animations */
@keyframes fadeIn {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}
.fade-in {
  animation: fadeIn 0.8s ease;
}
</style>
""", unsafe_allow_html=True)


# Load model
model = joblib.load("forecast_model.pkl")
data = pd.read_csv("supermarket_sales.csv")

st.markdown('<div class="fade-in">', unsafe_allow_html=True)
st.title("📈 Demand Forecasting Dashboard")
st.markdown('</div>', unsafe_allow_html=True)


# Sidebar
st.sidebar.header("🔍 Filters")

# Date Filter
if "Order_Date" in data.columns:
    data["Order_Date"] = pd.to_datetime(data["Order_Date"])
    min_date, max_date = data["Order_Date"].min(), data["Order_Date"].max()

    selected_dates = st.sidebar.date_input("Select Date Range",
                                           [min_date, max_date])
    start_date, end_date = selected_dates

    filtered_data = data[
        (data["Order_Date"] >= pd.to_datetime(start_date)) &
        (data["Order_Date"] <= pd.to_datetime(end_date))
    ]
else:
    filtered_data = data.copy()

# Product filter
if "Product_Name" in data.columns:
    product = st.sidebar.selectbox("Select Product",
                                   ["All"] + sorted(data["Product_Name"].unique()))
    if product != "All":
        filtered_data = filtered_data[filtered_data["Product_Name"] == product]

st.sidebar.info(f"Total records selected: **{len(filtered_data)}**")


# Prediction
features = ["Order_ID", "Units_Sold", "Target", "Deal_Size"]
features = [f for f in features if f in filtered_data.columns]

X = filtered_data[features]
predictions = model.predict(X)
filtered_data["Forecast"] = predictions


# Tabs UI
tab1, tab2, tab3 = st.tabs([
    "📈 Forecast Chart",
    "📊 Insights",
    "📄 Data Table"
])

# TAB 1 – Line Chart
with tab1:
    st.subheader("📈 Actual vs Forecast (Animated)")

    if "Revenue" in filtered_data.columns:
        fig = px.line(
            filtered_data,
            x="Order_Date",
            y=["Revenue", "Forecast"],
            markers=True,
            title="Revenue vs Forecast",
            color_discrete_sequence=["#2b4eff", "#ff7b00"]
        )
        fig.update_layout(hovermode="x unified", transition_duration=600)
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Revenue column not found.")


# TAB 2 – KPIs
with tab2:
    st.subheader("📊 Key Metrics")

    if "Revenue" in filtered_data.columns:
        actual_total = filtered_data["Revenue"].sum()
    else:
        actual_total = 0

    forecast_total = filtered_data["Forecast"].sum()
    diff = forecast_total - actual_total

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="metric-card fade-in">', unsafe_allow_html=True)
        st.metric("Actual Revenue", f"${actual_total:,.0f}")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="metric-card fade-in">', unsafe_allow_html=True)
        st.metric("Forecasted Revenue", f"${forecast_total:,.0f}")
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="metric-card fade-in">', unsafe_allow_html=True)
        st.metric("Difference", f"${diff:,.0f}")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    fig2 = px.histogram(
        filtered_data,
        x="Forecast",
        nbins=30,
        title="Forecast Distribution",
        color_discrete_sequence=["#2b4eff"]
    )
    fig2.update_layout(transition_duration=600)
    st.plotly_chart(fig2, use_container_width=True)


# TAB 3 – Table
with tab3:
    st.subheader("📄 Filtered Data")

    st.dataframe(filtered_data, use_container_width=True)

    st.download_button(
        "⬇ Download CSV",
        data=filtered_data.to_csv(index=False),
        file_name="filtered_data.csv"
    )

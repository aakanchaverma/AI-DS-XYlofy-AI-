# ============================================================
# SALES FORECASTING & DEMAND INTELLIGENCE SYSTEM
# ============================================================
# Streamlit Dashboard
#
# Developed By:
# Aakancha Verma
#
# Internship Project
# ============================================================

# ------------------------------------------------------------
# Import Required Libraries
# ------------------------------------------------------------
import warnings

import numpy as np
import pandas as pd

import streamlit as st

import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


# ------------------------------------------------------------
# Streamlit Page Configuration
# ------------------------------------------------------------
st.set_page_config(
    page_title="Sales Forecasting & Demand Intelligence",
    page_icon="📈",
    layout="wide"
)


# ------------------------------------------------------------
# Dashboard Title
# ------------------------------------------------------------
st.title("📈 End-to-End Sales Forecasting & Demand Intelligence System")

st.markdown(
    """
Interactive dashboard for sales analysis, forecasting,
anomaly detection and demand segmentation.
"""
)


# ------------------------------------------------------------
# Sidebar Navigation
# ------------------------------------------------------------
page = st.sidebar.radio(

    "Navigation",

    [
        "Sales Overview",
        "Forecast Explorer",
        "Anomaly Report",
        "Demand Segments"
    ]

)


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    dataframe = pd.read_csv("train.csv")

    dataframe["Order Date"] = pd.to_datetime(
        dataframe["Order Date"],
        dayfirst=True
    )

    dataframe["Ship Date"] = pd.to_datetime(
        dataframe["Ship Date"],
        dayfirst=True
    )

    dataframe["Year"] = dataframe["Order Date"].dt.year
    dataframe["Month"] = dataframe["Order Date"].dt.month
    dataframe["Quarter"] = dataframe["Order Date"].dt.quarter

    dataframe["Season"] = (
        dataframe["Month"] % 12 // 3 + 1
    )

    return dataframe


# ============================================================
# LOAD DATASET
# ============================================================

processed_df = load_data()


# ============================================================
# MONTHLY SALES
# ============================================================

monthly_sales_df = (
    processed_df
    .groupby(
        pd.Grouper(
            key="Order Date",
            freq="ME"
        )
    )["Sales"]
    .sum()
    .reset_index()
)


# ============================================================
# WEEKLY SALES
# ============================================================

weekly_sales_df = (
    processed_df
    .groupby(
        pd.Grouper(
            key="Order Date",
            freq="W"
        )
    )["Sales"]
    .sum()
    .reset_index()
)


# ============================================================
# HELPER FUNCTION
# SARIMA FORECAST
# ============================================================

BEST_ORDER = (1, 0, 2)

BEST_SEASONAL_ORDER = (0, 1, 1, 12)


def forecast_segment(column_name, value, horizon):

    segment_series = (
        processed_df[
            processed_df[column_name] == value
        ]
        .groupby(
            pd.Grouper(
                key="Order Date",
                freq="ME"
            )
        )["Sales"]
        .sum()
        .asfreq("ME")
        .fillna(0)
    )

    model = SARIMAX(

        segment_series,

        order=BEST_ORDER,

        seasonal_order=BEST_SEASONAL_ORDER,

        enforce_stationarity=False,

        enforce_invertibility=False

    )

    results = model.fit(disp=False)

    forecast = results.forecast(steps=horizon)

    return forecast


# ============================================================
# HELPER FUNCTION
# PRODUCT SEGMENTATION
# ============================================================

def create_cluster_dataset():

    monthly_subcategory_sales = (
        processed_df
        .groupby(
            [
                "Sub-Category",
                pd.Grouper(
                    key="Order Date",
                    freq="ME"
                )
            ]
        )["Sales"]
        .sum()
        .reset_index()
    )

    total_sales = (
        processed_df
        .groupby("Sub-Category")["Sales"]
        .sum()
    )

    growth_rate = (
        processed_df
        .groupby(
            [
                "Sub-Category",
                "Year"
            ]
        )["Sales"]
        .sum()
        .unstack(fill_value=0)
    )

    growth_rate = (
        (
            growth_rate.iloc[:, -1]
            -
            growth_rate.iloc[:, 0]
        )
        /
        growth_rate.iloc[:, 0]
    ) * 100

    growth_rate = growth_rate.replace(
        [np.inf, -np.inf],
        0
    ).fillna(0)

    volatility = (
        monthly_subcategory_sales
        .groupby("Sub-Category")["Sales"]
        .std()
    )

    average_order = (
        processed_df
        .groupby("Sub-Category")["Sales"]
        .mean()
    )

    cluster_df = pd.DataFrame({

        "Total Sales": total_sales,

        "Growth Rate": growth_rate,

        "Sales Volatility": volatility,

        "Average Order Value": average_order

    })

    cluster_df = cluster_df.fillna(0)

    return cluster_df

# ============================================================
# PAGE 1 : SALES OVERVIEW DASHBOARD
# ============================================================

if page == "Sales Overview":

    st.header("📊 Sales Overview Dashboard")

    # --------------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------------
    total_sales = processed_df["Sales"].sum()

    total_orders = processed_df["Order ID"].nunique()

    total_customers = processed_df["Customer ID"].nunique()

    average_sales = processed_df["Sales"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Sales",
        f"${total_sales:,.2f}"
    )

    col2.metric(
        "Orders",
        f"{total_orders:,}"
    )

    col3.metric(
        "Customers",
        f"{total_customers:,}"
    )

    col4.metric(
        "Average Order Value",
        f"${average_sales:,.2f}"
    )

    st.divider()

    # --------------------------------------------------------
    # YEARLY SALES
    # --------------------------------------------------------
    yearly_sales = (
        processed_df
        .groupby("Year")["Sales"]
        .sum()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9,5))

    ax.bar(
        yearly_sales["Year"].astype(str),
        yearly_sales["Sales"]
    )

    ax.set_title("Total Sales by Year")

    ax.set_xlabel("Year")

    ax.set_ylabel("Sales")

    st.pyplot(fig)

    st.divider()

    # --------------------------------------------------------
    # MONTHLY SALES TREND
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(

        monthly_sales_df["Order Date"],

        monthly_sales_df["Sales"],

        linewidth=2

    )

    ax.set_title("Monthly Sales Trend")

    ax.set_xlabel("Date")

    ax.set_ylabel("Sales")

    ax.grid(alpha=0.30)

    st.pyplot(fig)

    st.divider()

    # --------------------------------------------------------
    # INTERACTIVE FILTERS
    # --------------------------------------------------------
    st.subheader("Sales by Region and Category")

    col1, col2 = st.columns(2)

    with col1:

        selected_region = st.selectbox(

            "Select Region",

            sorted(
                processed_df["Region"].unique()
            )

        )

    with col2:

        selected_category = st.selectbox(

            "Select Category",

            sorted(
                processed_df["Category"].unique()
            )

        )

    filtered_df = processed_df[

        (processed_df["Region"] == selected_region)

        &

        (processed_df["Category"] == selected_category)

    ]

    st.write(
        f"Showing sales for **{selected_region}** region and **{selected_category}** category."
    )

    if filtered_df.empty:

        st.warning("No records found.")

    else:

        region_category_sales = (

            filtered_df

            .groupby(

                pd.Grouper(

                    key="Order Date",

                    freq="ME"

                )

            )["Sales"]

            .sum()

            .reset_index()

        )

        fig, ax = plt.subplots(figsize=(11,5))

        ax.plot(

            region_category_sales["Order Date"],

            region_category_sales["Sales"],

            linewidth=2

        )

        ax.set_title(

            f"{selected_region} Region - {selected_category} Category"

        )

        ax.set_xlabel("Date")

        ax.set_ylabel("Sales")

        ax.grid(alpha=0.30)

        st.pyplot(fig)

    st.divider()

    st.success("Sales Overview Dashboard loaded successfully.")

    # ============================================================
# PAGE 2 : FORECAST EXPLORER
# ============================================================

elif page == "Forecast Explorer":

    st.header("🔮 Forecast Explorer")

    st.write(
        """
        Generate future sales forecasts using the
        **Optimized SARIMA Model**, which achieved the
        best overall performance during model comparison.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # FORECAST TYPE
    # --------------------------------------------------------
    forecast_type = st.selectbox(

        "Forecast By",

        [
            "Category",
            "Region"
        ]

    )

    # --------------------------------------------------------
    # SEGMENT SELECTION
    # --------------------------------------------------------
    if forecast_type == "Category":

        selected_value = st.selectbox(

            "Select Category",

            [
                "Furniture",
                "Technology",
                "Office Supplies"
            ]

        )

        column_name = "Category"

    else:

        selected_value = st.selectbox(

            "Select Region",

            [
                "West",
                "East"
            ]

        )

        column_name = "Region"

    # --------------------------------------------------------
    # FORECAST HORIZON
    # --------------------------------------------------------
    horizon = st.slider(

        "Forecast Horizon (Months)",

        min_value=1,

        max_value=3,

        value=3

    )

    st.divider()

    # --------------------------------------------------------
    # GENERATE FORECAST
    # --------------------------------------------------------
    forecast = forecast_segment(

        column_name,

        selected_value,

        horizon

    )

    # --------------------------------------------------------
    # DISPLAY TABLE
    # --------------------------------------------------------
    forecast_df = pd.DataFrame({

        "Forecast Month": forecast.index,

        "Predicted Sales": forecast.values

    })

    st.subheader("Forecast Values")

    st.dataframe(

        forecast_df.style.format({

            "Predicted Sales": "${:,.2f}"

        }),

        use_container_width=True

    )

    # --------------------------------------------------------
    # FORECAST CHART
    # --------------------------------------------------------
    historical_sales = (

        processed_df

        [

            processed_df[column_name]

            ==

            selected_value

        ]

        .groupby(

            pd.Grouper(

                key="Order Date",

                freq="ME"

            )

        )["Sales"]

        .sum()

    )

    fig, ax = plt.subplots(figsize=(11,5))

    ax.plot(

        historical_sales.index,

        historical_sales.values,

        label="Historical Sales",

        linewidth=2

    )

    ax.plot(

        forecast.index,

        forecast.values,

        marker="o",

        linewidth=2,

        label="Forecast"

    )

    ax.set_title(

        f"{selected_value} Sales Forecast"

    )

    ax.set_xlabel("Date")

    ax.set_ylabel("Sales")

    ax.grid(alpha=0.30)

    ax.legend()

    st.pyplot(fig)

    st.divider()

    # --------------------------------------------------------
    # MODEL PERFORMANCE
    # --------------------------------------------------------
    st.subheader("Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(

        "MAE",

        "14,558.21"

    )

    col2.metric(

        "RMSE",

        "18,869.81"

    )

    col3.metric(

        "MAPE",

        "13.96 %"

    )

    st.success(
        "Optimized SARIMA was selected because it achieved the lowest MAPE during model comparison."
    )

    # ============================================================
# PAGE 3 : ANOMALY REPORT
# ============================================================

elif page == "Anomaly Report":

    st.header("🚨 Sales Anomaly Report")

    st.write(
        """
        Isolation Forest is used to identify unusual weekly
        sales patterns that may represent exceptionally high
        or low demand compared to normal business behaviour.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # PREPARE WEEKLY SALES
    # --------------------------------------------------------
    anomaly_df = weekly_sales_df.copy()

    anomaly_df["Rolling Mean"] = (
        anomaly_df["Sales"]
        .rolling(window=4)
        .mean()
        .bfill()
    )

    anomaly_df["Rolling Std"] = (
        anomaly_df["Sales"]
        .rolling(window=4)
        .std()
        .bfill()
    )

    # --------------------------------------------------------
    # ISOLATION FOREST
    # --------------------------------------------------------
    model = IsolationForest(

        contamination=0.05,

        random_state=42

    )

    anomaly_df["Anomaly"] = model.fit_predict(

        anomaly_df[
            [
                "Sales",
                "Rolling Mean",
                "Rolling Std"
            ]
        ]

    )

    detected_anomalies = anomaly_df[
        anomaly_df["Anomaly"] == -1
    ]

    # --------------------------------------------------------
    # CHART
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(

        anomaly_df["Order Date"],

        anomaly_df["Sales"],

        linewidth=2,

        label="Weekly Sales"

    )

    ax.scatter(

        detected_anomalies["Order Date"],

        detected_anomalies["Sales"],

        s=80,

        marker="o",

        label="Anomalies"

    )

    ax.set_title("Weekly Sales Anomaly Detection")

    ax.set_xlabel("Date")

    ax.set_ylabel("Sales")

    ax.grid(alpha=0.30)

    ax.legend()

    st.pyplot(fig)

    st.divider()

    # --------------------------------------------------------
    # TABLE
    # --------------------------------------------------------
    st.subheader("Detected Anomalies")

    display_df = detected_anomalies[
        [
            "Order Date",
            "Sales"
        ]
    ].copy()

    display_df["Order Date"] = (
        display_df["Order Date"]
        .dt.strftime("%d-%m-%Y")
    )

    st.dataframe(

        display_df,

        use_container_width=True

    )

    st.metric(

        "Total Anomalies Detected",

        len(display_df)

    )

    st.success(
        "Potential demand spikes and drops identified successfully."
    )

    # ============================================================
# PAGE 4 : PRODUCT DEMAND SEGMENTS
# ============================================================

elif page == "Demand Segments":

    st.header("📦 Product Demand Segmentation")

    st.write(
        """
        Product sub-categories are grouped into demand segments
        using the K-Means clustering algorithm. These groups help
        businesses adopt different inventory strategies for
        different types of products.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # CREATE CLUSTER DATASET
    # --------------------------------------------------------
    cluster_df = create_cluster_dataset()

    # --------------------------------------------------------
    # SCALE FEATURES
    # --------------------------------------------------------
    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(cluster_df)

    # --------------------------------------------------------
    # K-MEANS
    # --------------------------------------------------------
    kmeans = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    cluster_df["Cluster"] = kmeans.fit_predict(scaled_features)

    # --------------------------------------------------------
    # PCA
    # --------------------------------------------------------
    pca = PCA(n_components=2)

    pca_result = pca.fit_transform(scaled_features)

    cluster_df["PCA1"] = pca_result[:, 0]
    cluster_df["PCA2"] = pca_result[:, 1]

    # --------------------------------------------------------
    # BUSINESS LABELS
    # --------------------------------------------------------
    cluster_labels = {
        0: "High Volume, Stable Demand",
        1: "Growing Demand",
        2: "Low Volume, High Volatility",
        3: "Declining Demand"
    }

    cluster_df["Demand Segment"] = (
        cluster_df["Cluster"]
        .map(cluster_labels)
    )

    # --------------------------------------------------------
    # PCA SCATTER PLOT
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 7))

    for cluster in sorted(cluster_df["Cluster"].unique()):

        subset = cluster_df[
            cluster_df["Cluster"] == cluster
        ]

        ax.scatter(
            subset["PCA1"],
            subset["PCA2"],
            s=120,
            label=cluster_labels[cluster]
        )

        for index, row in subset.iterrows():

            ax.text(
                row["PCA1"] + 0.03,
                row["PCA2"] + 0.03,
                index,
                fontsize=8
            )

    ax.set_title("Product Demand Segmentation")

    ax.set_xlabel("Principal Component 1")

    ax.set_ylabel("Principal Component 2")

    ax.grid(alpha=0.30)

    ax.legend()

    st.pyplot(fig)

    st.divider()

    # --------------------------------------------------------
    # SEGMENT SUMMARY
    # --------------------------------------------------------
    st.subheader("Demand Segment Summary")

    summary = (
        cluster_df["Demand Segment"]
        .value_counts()
        .rename_axis("Demand Segment")
        .reset_index(name="Sub-Categories")
    )

    st.dataframe(
        summary,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------------
    # SUB-CATEGORY TABLE
    # --------------------------------------------------------
    st.subheader("Product Demand Groups")

    display_df = cluster_df[
        [
            "Total Sales",
            "Growth Rate",
            "Sales Volatility",
            "Average Order Value",
            "Demand Segment"
        ]
    ].copy()

    st.dataframe(
        display_df.round(2),
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------------
    # STOCKING STRATEGY
    # --------------------------------------------------------
    st.subheader("Recommended Stocking Strategy")

    strategy_df = pd.DataFrame({

        "Demand Segment": [

            "High Volume, Stable Demand",

            "Growing Demand",

            "Low Volume, High Volatility",

            "Declining Demand"

        ],

        "Recommended Strategy": [

            "Maintain high inventory and frequent replenishment.",

            "Increase stock gradually while monitoring demand.",

            "Maintain limited stock and replenish cautiously.",

            "Reduce inventory and monitor sales regularly."

        ]

    })

    st.table(strategy_df)

    st.success(
        "Demand segmentation completed successfully."
    )
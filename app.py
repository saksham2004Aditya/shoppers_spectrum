import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pandas.api.types import is_numeric_dtype

# -------------------------------
# PAGE CONFIGURATION & CUSTOM THEME INJECTION
# -------------------------------
st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide"
)

# Custom CSS to align with the slick, dark-themed image mockup
st.markdown("""
    <style>
    /* Main Background & Accent styling */
    .stApp {
        background-color: #0b1528;
        color: #f0f4f8;
    }
    
    /* Header badges styling */
    .badge-container {
        display: flex;
        gap: 10px;
        margin-top: 15px;
        margin-bottom: 25px;
    }
    .badge {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.15);
        padding: 6px 16px;
        border-radius: 20px;
        font-size: 14px;
        font-weight: 500;
        color: #90caf9;
    }
    
    /* Landing Cards grid design */
    .card-box {
        background-color: #112240;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 24px;
        height: 220px;
        margin-bottom: 20px;
    }
    .card-title {
        font-size: 20px;
        font-weight: 600;
        color: #ffffff;
        margin-bottom: 12px;
    }
    .card-desc {
        font-size: 14px;
        color: #a0aec0;
        line-height: 1.6;
    }
    
    /* Custom Sidebar adjustments */
    section[data-testid="stSidebar"] {
        background-color: #070d19 !important;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------------
# LOAD DATA & MODELS
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def get_feature_columns(df):
    excluded = {"Cluster", "CustomerID", "id", "Customer Segment", "customer_segment"}
    return [col for col in df.columns if col not in excluded and is_numeric_dtype(df[col])]


@st.cache_data
def load_data():
    data_path = os.path.join(BASE_DIR, "data", "customer_segments.csv")
    return pd.read_csv(data_path)


@st.cache_resource
def load_models():
    kmeans_path = os.path.join(BASE_DIR, "models", "kmeans.pkl")
    scaler_path = os.path.join(BASE_DIR, "models", "scaler.pkl")
    similarity_path = os.path.join(BASE_DIR, "models", "product_similarity.pkl")
    matrix_path = os.path.join(BASE_DIR, "models", "customer_product_matrix.pkl")

    kmeans = joblib.load(kmeans_path)
    scaler = joblib.load(scaler_path)
    similarity = joblib.load(similarity_path)
    customer_matrix = joblib.load(matrix_path)

    return kmeans, scaler, similarity, customer_matrix


def main():
    try:
        df = load_data()
        kmeans, scaler, similarity_df, customer_product_matrix = load_models()
    except Exception as e:
        st.error(f"Error loading data or models: {e}")
        st.info("Please verify your folder names and file placements match your project layout structure.")
        st.stop()

    # -------------------------------
    # SIDEBAR NAVIGATION
    # -------------------------------
    st.sidebar.markdown("<p style='color:#63b3ed; font-weight:700; font-size:12px; letter-spacing:1px; margin-bottom:5px;'>SHOPPER SPECTRUM</p>", unsafe_allow_html=True)
    st.sidebar.title("Shopper Spectrum")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation System",
        [
            "Home",
            "Business Dashboard",
            "Customer Segmentation",
            "Product Recommendation",
            "Business Insights",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    # Sidebar Lower Meta-info card
    st.sidebar.markdown("<br><br>", unsafe_allow_html=True)
    st.sidebar.markdown("""
        <div style="background-color: rgba(255,255,255,0.04); padding: 15px; border-radius: 8px;">
            <p style="font-size:13px; color:#cbd5e0; margin:0;">
            Customer intelligence, segmentation, and product recommendations for retail decision makers.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # -------------------------------
    # 1. HOME PAGE
    # -------------------------------
    if page == "Home":
        st.markdown("<p style='color:#63b3ed; font-weight:700; letter-spacing:1px; margin-bottom:-5px;'>SHOPPER SPECTRUM</p>", unsafe_allow_html=True)
        st.markdown("<h1 style='font-size: 48px; font-weight: 800; margin-bottom:15px;'>Shopper Spectrum</h1>", unsafe_allow_html=True)

        st.markdown(
            "<p style='font-size: 18px; color: #a0aec0; max-width: 850px; line-height: 1.6;'>"
            "A polished retail intelligence application that turns transaction data into customer segments, "
            "product recommendations, and executive business actions."
            "</p>",
            unsafe_allow_html=True
        )

        st.markdown("""
            <div class="badge-container">
                <div class="badge">RFM Segmentation</div>
                <div class="badge">Recommendation Engine</div>
                <div class="badge">Executive Insights</div>
                <div class="badge">Deployment Ready</div>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
                <div class="card-box">
                    <div class="card-title">Business Dashboard</div>
                    <div class="card-desc">Explore revenue, countries, top products, seasonality, and segment performance with interactive filters.</div>
                </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
                <div class="card-box">
                    <div class="card-title">Customer Segmentation</div>
                    <div class="card-desc">Enter RFM values and classify a customer into a business-friendly segment with recommended next actions.</div>
                </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
                <div class="card-box">
                    <div class="card-title">Product Recommendations</div>
                    <div class="card-desc">Search a product and discover likely complementary items for cross-sell and bundle campaigns.</div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric(label="Analyzed Active Footprint", value=f"{len(df):,}")
        with m2:
            clusters = df['Cluster'].nunique() if 'Cluster' in df.columns else "N/A"
            st.metric(label="Isolated Cluster Tiers", value=clusters)
        with m3:
            st.metric(label="ML Pipeline Status", value="Active / Live")

    # -------------------------------
    # 2. BUSINESS DASHBOARD
    # -------------------------------
    elif page == "Business Dashboard":
        st.title("📊 Business & Historical Dashboard")
        st.write("Explore structural customer distributions and transaction data tables:")

        st.dataframe(df, use_container_width=True)

        st.markdown("### Operational Data Describe Matrix")
        st.write(df.describe())

# -------------------------------
# 3. CUSTOMER SEGMENTATION PAGE
# -------------------------------
    elif page == "Customer Segmentation":
        st.title("👥 Predict Customer Segment Tier")
        st.write("Input transaction behaviors to map this profile to an active cluster pipeline.")

        feature_cols = get_feature_columns(df)
        input_data = {}

        if feature_cols:
            st.markdown("#### Input Target Metrics:")
            cols = st.columns(min(len(feature_cols), 3))
            for idx, col_name in enumerate(feature_cols):
                with cols[idx % 3]:
                    numeric_series = pd.to_numeric(df[col_name], errors='coerce')
                    min_val = float(numeric_series.min()) if numeric_series.notna().any() else 0.0
                    max_val = float(numeric_series.max()) if numeric_series.notna().any() else 1.0
                    mean_val = float(numeric_series.mean()) if numeric_series.notna().any() else 0.0

                    if not np.isfinite(min_val):
                        min_val = 0.0
                    if not np.isfinite(max_val):
                        max_val = 1.0
                    if not np.isfinite(mean_val):
                        mean_val = 0.0

                    if min_val == max_val:
                        min_val -= 1.0
                        max_val += 1.0

                    input_data[col_name] = st.number_input(
                        f"{col_name}",
                        min_value=min_val,
                        max_value=max_val,
                        value=mean_val,
                    )

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Predict Segment Tier", type="primary"):
                try:
                    input_df = pd.DataFrame([input_data], columns=feature_cols)
                    scaled_input = scaler.transform(input_df)
                    predicted_cluster = kmeans.predict(scaled_input)[0]

                    st.success(f"🎉 Profile Group Classified into: **Cluster Group {predicted_cluster}**")

                    if 'Cluster' in df.columns:
                        st.markdown("**Segment Clustering Core Vector Metric Means:**")
                        cluster_info = df[df['Cluster'] == predicted_cluster]
                        st.dataframe(cluster_info[feature_cols].mean().to_frame().T)
                except Exception as e:
                    st.error(f"Unable to generate segment prediction: {e}")
        else:
            st.error("Missing structural target numeric dimensions inside loaded schema.")

    # -------------------------------
    # 4. PRODUCT RECOMMENDATION
    # -------------------------------
    elif page == "Product Recommendation":
        st.title("🛍 Machine Learning Recommendations")

        rec_type = st.radio("Recommendation Execution Parameters:", ["Account ID Filtering", "Item-to-Item Proximity Engine"])
        st.markdown("---")

        if rec_type == "Account ID Filtering":
            available_customers = customer_product_matrix.index.tolist()
            selected_customer = st.selectbox("Isolate Active Target ID Vector:", available_customers)

            if st.button("Generate Catalog Matches", type="primary"):
                try:
                    customer_vector = customer_product_matrix.loc[selected_customer]
                    recommendations = customer_vector.sort_values(ascending=False).head(5).index.tolist()

                    st.write("### Top Ranked Alternative Items Recommended:")
                    for item in recommendations:
                        st.write(f"- 📦 **Product Catalog Key:** {item}")
                except Exception as e:
                    st.error(f"Failed loading query dimensions: {e}")

        elif rec_type == "Item-to-Item Proximity Engine":
            available_items = similarity_df.index.tolist()
            selected_item = st.selectbox("Select Target Anchor SKU/Product:", available_items)

            if st.button("Query Matrix Alternatives", type="primary"):
                try:
                    similar_items = similarity_df[selected_item].sort_values(ascending=False).iloc[1:6].index.tolist()

                    st.write("### Related Matrix Products Found (High Affinity):")
                    for item in similar_items:
                        st.write(f"- 🔄 Alternative Core Identifier: **{item}**")
                except Exception as e:
                    st.error(f"Failure running indexing vectors: {e}")

    # -------------------------------
    # 5. BUSINESS INSIGHTS
    # -------------------------------
    elif page == "Business Insights":
        st.title("📈 Strategic Business Distributions")
        st.write("Isolate transactional columns to spot data distributions.")

        num_cols = get_feature_columns(df)
        if num_cols:
            selected_col = st.selectbox("Choose feature layer for breakdown tracking:", num_cols)
            chart_data = df[selected_col].value_counts().sort_index()
            st.bar_chart(chart_data)
        else:
            st.warning("No structural plotting dimensions present.")

    # -------------------------------
    # 6. ABOUT PROJECT
    # -------------------------------
    elif page == "About Project":
        st.title("ℹ️ Sandbox Specifications")
        st.markdown(
            """
            **System Identifier:** Shopper Spectrum Intelligence Application Engine  
            **Environment:** Sandbox Showcase Deployment Tier  
            
            ### Architecture Framework Breakdown
            - **Unsupervised Learning Framework:** Core metrics are run through an optimized `KMeans` cluster pipeline scaling parameters via standard normal variation transforms.
            - **Vector Proximity Engines:** Dense indexing calculations running spatial calculations via matrix dot-products to track user preferences over historical vectors.
            
            *Maintained and deployed as an Internship Technical Showcase Project presentation.*
            """
        )


if __name__ == "__main__":
    main()
import streamlit as st
import pandas as pd
import joblib
import os

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------
st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide"
)

# -------------------------------
# LOAD DATA & MODELS (LOOKS INSIDE FOLDERS)
# -------------------------------
# Dynamically locate the folder where app.py resides
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_data
def load_data():
    # Looks inside the 'data' folder right next to app.py
    data_path = os.path.join(BASE_DIR, "data", "customer_segments.csv")
    return pd.read_csv(data_path)

@st.cache_resource
def load_models():
    # LOOKS INSIDE THE 'models' FOLDER NOW
    kmeans_path = os.path.join(BASE_DIR, "models", "kmeans.pkl")
    scaler_path = os.path.join(BASE_DIR, "models", "scaler.pkl")
    similarity_path = os.path.join(BASE_DIR, "models", "product_similarity.pkl")
    matrix_path = os.path.join(BASE_DIR, "models", "customer_product_matrix.pkl")
    
    kmeans = joblib.load(kmeans_path)
    scaler = joblib.load(scaler_path)
    similarity = joblib.load(similarity_path)
    customer_matrix = joblib.load(matrix_path)
    
    return kmeans, scaler, similarity, customer_matrix

# Load assets safely
try:
    df = load_data()
    kmeans, scaler, similarity_df, customer_product_matrix = load_models()
except Exception as e:
    st.error(f"Error loading data or models: {e}")
    st.info("Please verify your file paths match your directory structure.")
    st.stop()

# -------------------------------
# SIDEBAR NAVIGATION
# -------------------------------
st.sidebar.title("🛒 Shopper Spectrum")
page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📊 Dataset",
        "📈 EDA",
        "👥 Customer Segmentation",
        "🛍 Product Recommendation",
        "ℹ️ About"
    ]
)

# -------------------------------
# 1. HOME PAGE
# -------------------------------
if page == "🏠 Home":
    st.title("🛒 Shopper Spectrum: Customer Analytics Dashboard")
    st.markdown("### Welcome to your Retail Analytics Hub!")
    st.write(
        "This platform leverages machine learning to unlock deep insights into consumer behavior. "
        "Navigate through the sidebar to explore data, analyze clusters, and generate personalized recommendations."
    )
    
    # Quick Summary Cards
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Total Customers Analyzed", value=len(df))
    with col2:
        clusters = df['Cluster'].nunique() if 'Cluster' in df.columns else "N/A"
        st.metric(label="Identified Segments", value=clusters)
    with col3:
        st.metric(label="Status", value="Models Active")

# -------------------------------
# 2. DATASET PAGE
# -------------------------------
elif page == "📊 Dataset":
    st.title("📊 Customer Dataset Overview")
    st.write("Explore the underlying processed historical data used for model generation:")
    
    st.dataframe(df, use_container_width=True)
    
    st.markdown("### Data Summary Statistics")
    st.write(df.describe())

# -------------------------------
# 3. EDA PAGE
# -------------------------------
elif page == "📈 EDA":
    st.title("📈 Exploratory Data Analysis")
    st.write("Analyze core distribution metrics across your shopper baseline.")
    
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    if num_cols:
        selected_col = st.selectbox("Select metric to visualize distribution:", num_cols)
        chart_data = df[selected_col].value_counts().sort_index()
        st.bar_chart(chart_data)
    else:
        st.warning("No structural numerical columns found to plot.")

# -------------------------------
# 4. CUSTOMER SEGMENTATION PAGE
# -------------------------------
# -------------------------------
# 4. CUSTOMER SEGMENTATION PAGE
# -------------------------------
elif page == "👥 Customer Segmentation":
    st.title("👥 Predict Customer Segment")
    st.write("Input a new customer's behavior attributes to classify their purchasing tier.")

    # Drop non-numerical columns or specific string columns like cluster labels
    # We select ONLY numerical columns, and exclude IDs and the raw 'Cluster' column
    feature_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    feature_cols = [col for col in feature_cols if col not in ['Cluster', 'CustomerID', 'id']]
    
    st.markdown("#### Enter Customer Metrics:")
    input_data = {}
    
    if feature_cols:
        cols = st.columns(min(len(feature_cols), 3))
        for idx, col_name in enumerate(feature_cols):
            with cols[idx % 3]:
                min_val = float(df[col_name].min())
                max_val = float(df[col_name].max())
                mean_val = float(df[col_name].mean())
                input_data[col_name] = st.number_input(f"{col_name}", min_value=min_val, max_value=max_val, value=mean_val)
                
        if st.button("Predict Segment Tier", type="primary"):
            input_df = pd.DataFrame([input_data])
            
            # Scale and predict
            scaled_input = scaler.transform(input_df)
            predicted_cluster = kmeans.predict(scaled_input)[0]
            
            st.success(f"🎉 This profile belongs to **Cluster Group {predicted_cluster}**")
            
            if 'Cluster' in df.columns:
                st.markdown("**Cluster Behavioral Profiling Averages:**")
                cluster_info = df[df['Cluster'] == predicted_cluster]
                st.dataframe(cluster_info[feature_cols].mean().to_frame().T)
    else:
        st.error("No valid numeric features found in the dataset to make predictions.")
# -------------------------------
# 5. PRODUCT RECOMMENDATION PAGE
# -------------------------------
elif page == "🛍 Product Recommendation":
    st.title("🛍 Collaborative Product Recommendations")
    
    rec_type = st.radio("Recommendation Strategy:", ["By Customer ID", "Item-to-Item Similarity"])
    
    if rec_type == "By Customer ID":
        available_customers = customer_product_matrix.index.tolist()
        selected_customer = st.selectbox("Select or Type Customer ID:", available_customers)
        
        if st.button("Generate Tailored Catalog"):
            try:
                customer_vector = customer_product_matrix.loc[selected_customer]
                recommendations = customer_vector.sort_values(ascending=False).head(5).index.tolist()
                
                st.write("### Recommended items for this buyer Profile:")
                for item in recommendations:
                    st.write(f"- 📦 **Product/Feature Key:** {item}")
            except Exception as e:
                st.error(f"Failed to isolate recommendations: {e}")
                
    elif rec_type == "Item-to-Item Similarity":
        available_items = similarity_df.index.tolist()
        selected_item = st.selectbox("Select Target Product:", available_items)
        
        if st.button("Find Similar Alternative Products"):
            try:
                similar_items = similarity_df[selected_item].sort_values(ascending=False).iloc[1:6].index.tolist()
                
                st.write("### Buyers who checked this item also evaluated:")
                for item in similar_items:
                    st.write(f"- 🔄 Item Key: **{item}**")
            except Exception as e:
                st.error(f"Failed pulling matrix coordinates: {e}")

# -------------------------------
# 6. ABOUT PAGE
# -------------------------------
elif page == "ℹ️ About":
    st.title("ℹ️ Project Scope")
    st.markdown(
        """
        **Project Name:** Shopper Spectrum  
        **Deployment Status:** Development Sandbox  
        
        ### Summary Breakdown
        - **Segmentation Engine:** Scikit-learn unsupervised `KMeans` clustered targets mapping out transaction frequency vs volume metrics.
        - **Recommendation Logic:** Dense similarity indexing matrices computing cosine similarity between product mapping vectors.
        
        *Developed for Internship Showcase Project presentation.*
        """
    )
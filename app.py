import streamlit as st
import pickle
import numpy as np

# 1. PAGE SETUP
st.set_page_config(page_title="Weather Comfort Predictor", page_icon="☀️", layout="centered")
st.markdown("<h1 style='text-align: center; color: #1F4E78;'>☀️ Outdoor Comfort Regression Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #566573;'>Compare continuous numerical predictions between your trained Linear Regression (reg_lin) and KNN Regressor (knn_model) models.</p>", unsafe_allow_html=True)
st.markdown("---")

# 2. SIDEBAR MODEL SELECTOR
st.sidebar.header("⚙️ Model Architecture")
selected_model_type = st.sidebar.selectbox(
    "Choose Active Model", 
    ["Linear Regression (reg_lin)", "KNN Regressor (knn_model)"]
)

# Load the models and scaler safely
@st.cache_resource
def load_assets(model_choice):
    # Load the selected machine learning model
    if model_choice == "Linear Regression (reg_lin)":
        with open('linear_regression_model.pkl', 'rb') as file:
            model = pickle.load(file)
    else:
        with open('knn_regression_model.pkl', 'rb') as file:
            model = pickle.load(file)
            
    # Load your StandardScaler object
    with open('scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)
        
    return model, scaler

try:
    active_model, data_scaler = load_assets(selected_model_type)
    st.sidebar.success(f"⚡ Active: {selected_model_type}")
    st.sidebar.success("✅ Scaler Loaded Successfully")
except FileNotFoundError:
    st.error("❌ Missing required files! Please ensure 'linear_regression_model.pkl', 'knn_regression_model.pkl', and 'scaler.pkl' are all in this folder.")
    st.stop()

# 3. INTERACTIVE DROPDOWNS & SLIDERS FOR USER INPUT
st.subheader("🌦️ Step 1: Base Categorical Context")
col1, col2, col3 = st.columns(3)
with col1:
    season_name = st.selectbox("Select Season", ["Winter", "Monsoon", "Summer", "Autumn"])
with col2:
    weather_type_name = st.selectbox("Select Weather Type", ["Cloudy", "Rainy", "Sunny"])
with col3:
    comfort_level_name = st.selectbox("Select General Feeling", ["Cold", "Comfortable", "Hot", "Humid"])

st.subheader("📊 Step 2: Fine-Tune Atmospheric Metrics")
temp_col, humid_col = st.columns(2)
with temp_col:
    temperature = st.slider("Temperature (°C)", min_value=15.0, max_value=35.0, value=25.0, step=0.1)
with humid_col:
    humidity = st.slider("Relative Humidity (%)", min_value=50, max_value=100, value=80, step=1)

wind_col, aqi_col = st.columns(2)
with wind_col:
    wind_speed = st.slider("Wind Speed (km/h)", min_value=5.0, max_value=40.0, value=20.0, step=0.1)
with aqi_col:
    air_quality = st.slider("Air Quality Index (AQI)", min_value=50, max_value=170, value=110, step=1)

rain_col, uv_col, vis_col = st.columns(3)
with rain_col:
    rainfall = st.slider("Rainfall (mm)", min_value=0.0, max_value=50.0, value=10.0, step=0.1)
with uv_col:
    uv_index = st.slider("UV Radiation Index", min_value=0.0, max_value=12.0, value=5.0, step=0.1)
with vis_col:
    visibility = st.slider("Visibility (km)", min_value=1.0, max_value=10.0, value=6.0, step=0.1)

# 4. ENCODE TEXT SELECTIONS TO NUMBERS
weather_mapping = {"Cloudy": 0, "Rainy": 1, "Sunny": 2}
season_mapping = {"Winter": 0, "Monsoon": 1, "Summer": 2, "Autumn": 3}
comfort_mapping = {"Cold": 0, "Comfortable": 1, "Hot": 2, "Humid": 3}

weather_encoded = weather_mapping[weather_type_name]
season_encoded = season_mapping[season_name]
comfort_encoded = comfort_mapping[comfort_level_name]

# 5. EXECUTION, SCALING, & OUTPUT
st.markdown("---")
if st.button(f"🚀 Predict Comfort Score via {selected_model_type}", use_container_width=True):
    
    # Extract only the numerical features that were passed to your scaler in Colab
    raw_numerical_features = np.array([[
        temperature, humidity, wind_speed, air_quality, 
        rainfall, uv_index, visibility
    ]])
    
    # Transform them using the loaded StandardScaler object
    scaled_numerical_features = data_scaler.transform(raw_numerical_features)
    
    # Combine the newly scaled numerical data with the encoded categorical data
    input_vector = np.hstack([
        scaled_numerical_features, 
        [[weather_encoded, season_encoded, comfort_encoded]]
    ])
    
    # Run prediction through the active regression model using scaled values
    predicted_score = active_model.predict(input_vector)[0]
    
    # Keep the final prediction within logical boundaries (0.0 to 10.0)
    final_score = max(0.0, min(10.0, predicted_score))
    
    # Render Result Card
    st.markdown("<h3 style='color: #1F4E78;'>🎯 Model Prediction Output:</h3>", unsafe_allow_html=True)
    st.success(f"📊 **Predicted Outdoor Comfort Score ({selected_model_type}):** {final_score:.2f} / 10.0")
    

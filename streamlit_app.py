import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from catboost import CatBoostRegressor
import shap
from sklearn.preprocessing import RobustScaler
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Sri Lankan Electricity Consumption Forecasting",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        color: black;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">⚡ Sri Lankan Residential Electricity Consumption Forecasting</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">CatBoost-based Daily Time Series Forecasting System</p>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Page", ["Home", "Data Exploration", "Model Prediction", "Model Explainability", "About"])

# Load data function - load smart meter data
@st.cache_data
def load_data():
    """Load the daily aggregated consumption data"""
    try:
        # Try to load pre-aggregated daily data if available
        if os.path.exists('models/daily_data.csv'):
            df = pd.read_csv('models/daily_data.csv')
            df['date'] = pd.to_datetime(df['date'])
            return df
        else:
            # Load smart meter files and aggregate
            import glob
            smart_meter_files = glob.glob('consumption_data/smart_meter/6hour_interval/*.csv')
            if not smart_meter_files:
                st.error("Smart meter data files not found!")
                return None
            
            dfs = []
            for file in smart_meter_files:
                try:
                    df_temp = pd.read_csv(file)
                    dfs.append(df_temp)
                except Exception as e:
                    st.warning(f"Error loading {file}: {e}")
            
            if not dfs:
                return None
            
            df = pd.concat(dfs, ignore_index=True)
            df['datetime'] = pd.to_datetime(df['DATE'] + ' ' + df['TIME'], errors='coerce')
            df['total_import'] = pd.to_numeric(df['TOTAL_IMPORT (kWh)'], errors='coerce')
            df = df.sort_values(['household_ID', 'datetime']).reset_index(drop=True)
            df['consumption'] = df.groupby('household_ID')['total_import'].diff()
            df.loc[df['consumption'] < 0, 'consumption'] = np.nan
            df['date'] = df['datetime'].dt.date
            df['date'] = pd.to_datetime(df['date'])
            
            # Aggregate to daily
            household_daily = df.groupby(['household_ID', 'date']).agg({'consumption': 'sum'}).reset_index()
            household_daily = household_daily[(household_daily['consumption'] >= 2) & (household_daily['consumption'] <= 200)]
            daily_data = household_daily.groupby('date').agg({
                'consumption': ['mean', 'std', 'min', 'max', 'median', 'count']
            }).reset_index()
            daily_data.columns = ['date', 'consumption_mean', 'consumption_std', 'consumption_min', 
                                 'consumption_max', 'consumption_median', 'household_count']
            daily_data['consumption'] = daily_data['consumption_mean']
            daily_data = daily_data.sort_values('date').reset_index(drop=True)
            return daily_data
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

# Load model function
@st.cache_resource
def load_model_files():
    """Load the trained CatBoost model, feature columns, and scaler"""
    try:
        model_path = 'models/catboost_electricity_model.cbm'
        if os.path.exists(model_path):
            model = CatBoostRegressor()
            model.load_model(model_path)
            feature_cols = joblib.load('models/feature_columns.pkl')
            scaler = joblib.load('models/feature_scaler_selected.pkl')
            return model, feature_cols, scaler
        else:
            return None, None, None
    except Exception as e:
        st.warning(f"Model files not found. Please run the notebook first to train the model. Error: {str(e)}")
        return None, None, None

# Feature engineering function for daily data (matching notebook)
def create_features_for_prediction(daily_data, next_date, historical_consumption, predictions):
    """Create features for daily prediction matching notebook implementation"""
    current_data = {}
    all_values = historical_consumption + predictions
    
    # Time-based features
    current_data['year'] = next_date.year
    current_data['month_num'] = next_date.month
    current_data['day_of_month'] = next_date.day
    current_data['day_of_week'] = next_date.dayofweek
    current_data['week_of_year'] = next_date.isocalendar().week
    current_data['quarter'] = next_date.quarter
    current_data['day_of_year'] = next_date.dayofyear
    current_data['is_weekend'] = 1 if next_date.dayofweek >= 5 else 0
    current_data['is_month_start'] = 1 if next_date.day <= 3 else 0
    current_data['is_month_end'] = 1 if next_date.day >= 28 else 0
    current_data['is_year_start'] = 1 if (next_date.month == 1 and next_date.day <= 3) else 0
    current_data['is_year_end'] = 1 if (next_date.month == 12 and next_date.day >= 28) else 0
    
    # Cyclical encoding
    current_data['day_of_week_sin'] = np.sin(2 * np.pi * next_date.dayofweek / 7)
    current_data['day_of_week_cos'] = np.cos(2 * np.pi * next_date.dayofweek / 7)
    current_data['month_sin'] = np.sin(2 * np.pi * next_date.month / 12)
    current_data['month_cos'] = np.cos(2 * np.pi * next_date.month / 12)
    current_data['day_of_year_sin'] = np.sin(2 * np.pi * next_date.dayofyear / 365.25)
    current_data['day_of_year_cos'] = np.cos(2 * np.pi * next_date.dayofyear / 365.25)
    
    # Trend
    current_data['trend'] = len(daily_data) + len(predictions)
    
    # Lag features
    if len(all_values) >= 1:
        current_data['lag_1'] = all_values[-1]
    if len(all_values) >= 2:
        current_data['lag_2'] = all_values[-2]
    if len(all_values) >= 3:
        current_data['lag_3'] = all_values[-3]
    if len(all_values) >= 7:
        current_data['lag_7'] = all_values[-7]
    if len(all_values) >= 14:
        current_data['lag_14'] = all_values[-14]
    if len(all_values) >= 30:
        current_data['lag_30'] = all_values[-30]
    
    # Rolling statistics
    if len(all_values) >= 7:
        current_data['rolling_mean_7'] = np.mean(all_values[-7:])
        current_data['rolling_std_7'] = np.std(all_values[-7:])
    if len(all_values) >= 14:
        current_data['rolling_mean_14'] = np.mean(all_values[-14:])
        current_data['rolling_std_14'] = np.std(all_values[-14:])
    if len(all_values) >= 30:
        current_data['rolling_mean_30'] = np.mean(all_values[-30:])
    
    # Rolling min/max
    if len(all_values) >= 7:
        current_data['rolling_min_7'] = np.min(all_values[-7:])
        current_data['rolling_max_7'] = np.max(all_values[-7:])
    
    # Day-over-day change
    if len(all_values) >= 2:
        current_data['dod_change'] = all_values[-1] - all_values[-2]
        current_data['dod_pct_change'] = ((all_values[-1] - all_values[-2]) / all_values[-2]) * 100 if all_values[-2] != 0 else 0
    else:
        current_data['dod_change'] = 0
        current_data['dod_pct_change'] = 0
    
    # Week-over-week change
    if len(all_values) >= 7:
        current_data['wow_change'] = all_values[-1] - all_values[-7]
        current_data['wow_pct_change'] = ((all_values[-1] - all_values[-7]) / all_values[-7]) * 100 if all_values[-7] != 0 else 0
    
    # EMA
    if len(all_values) >= 7:
        current_data['ema_7'] = np.mean(all_values[-7:])
    if len(all_values) >= 14:
        current_data['ema_14'] = np.mean(all_values[-14:])
    
    # Household count and aggregated stats (use last known values)
    if 'household_count' in daily_data.columns:
        current_data['household_count'] = daily_data['household_count'].iloc[-1] if len(daily_data) > 0 else 100
    if 'consumption_std' in daily_data.columns:
        current_data['consumption_std'] = daily_data['consumption_std'].iloc[-1] if len(daily_data) > 0 else daily_data['consumption'].std()
    if 'consumption_min' in daily_data.columns:
        current_data['consumption_min'] = daily_data['consumption_min'].iloc[-1] if len(daily_data) > 0 else daily_data['consumption'].min()
    if 'consumption_max' in daily_data.columns:
        current_data['consumption_max'] = daily_data['consumption_max'].iloc[-1] if len(daily_data) > 0 else daily_data['consumption'].max()
    if 'consumption_median' in daily_data.columns:
        current_data['consumption_median'] = daily_data['consumption_median'].iloc[-1] if len(daily_data) > 0 else daily_data['consumption'].median()
    
    return current_data

# Home Page
# Home Page
if page == "Home":

    # Hero section
    st.markdown("""
    <div style="background: linear-gradient(90deg, #1f77b4, #4fa3d1);
                padding: 2.5rem;
                border-radius: 15px;
                color: white;
                margin-bottom: 2rem;">
        <h1 style="font-size: 2.6rem; margin-bottom: 0.5rem; text-align: center;">
            ⚡ Smart Electricity Consumption Forecasting
        </h1>
        <p style="font-size: 1.2rem; margin-bottom: 0; text-align: center;">
            Daily electricity demand prediction for Sri Lankan households
        </p>
        <p style="font-size: 1rem; opacity: 0.9; text-align: center;">
            Powered by <b>CatBoost</b> • Smart Meter Data • Explainable AI (SHAP)
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Key highlights
    st.markdown("### 🚀 Why This System Matters")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="metric-card">
        🔮 <b>Accurate Forecasting</b><br>
        Predict daily electricity demand using historical smart meter data.
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
        ⚙️ <b>Grid Optimization</b><br>
        Supports power generation planning and load balancing.
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
        🌱 <b>Renewable Ready</b><br>
        Helps integrate solar and wind energy more efficiently.
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="metric-card">
        🔍 <b>Explainable AI</b><br>
        Understand predictions using SHAP feature explanations.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # What the app can do
    st.markdown("""
    ## 🧠 What Can You Do With This App?

    ✅ **Explore historical electricity consumption**  
    Visualize daily, weekly, and monthly usage trends across Sri Lankan households.

    ✅ **Generate future consumption forecasts**  
    Predict electricity demand for the next **1–30 days** using a trained CatBoost model.

    ✅ **Understand model decisions**  
    Use **feature importance** and **SHAP values** to explain why the model makes each prediction.

    ✅ **Support data-driven energy planning**  
    Useful for utilities, policymakers, researchers, and smart grid initiatives.
    """)

    st.markdown("---")

    # Model summary section
    st.markdown("""
    ## 🤖 Model at a Glance

    | Component | Description |
    |---------|-------------|
    | **Algorithm** | CatBoost Regressor |
    | **Data Source** | Smart Meter (6-hour → Daily aggregation) |
    | **Forecast Type** | Daily electricity consumption |
    | **Features** | Lag values, rolling stats, cyclical encoding, trends |
    | **Scaler** | RobustScaler |
    | **Explainability** | SHAP (TreeExplainer) |

    The model is trained on **700+ days** of real residential electricity usage data.
    """)

    st.markdown("---")

    # How to get started
    st.markdown("""
    ## 🧭 How to Get Started

    1️⃣ **Go to _Data Exploration_**  
    → Understand historical patterns and seasonality  

    2️⃣ **Open _Model Prediction_**  
    → Forecast future electricity demand  

    3️⃣ **Visit _Model Explainability_**  
    → See how each feature influences predictions  

    Use the **sidebar navigation** to move between sections.
    """)

    st.info(
        "💡 Tip: This system is ideal for academic research, smart grid planning, and AI-based energy forecasting demos."
    )

# Data Exploration Page
elif page == "Data Exploration":
    st.header("📊 Data Exploration")
    
    df = load_data()
    if df is not None:
        # Overview metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Days", f"{len(df):,}")
        with col2:
            st.metric("Date Range", f"{df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}")
        with col3:
            st.metric("Avg Daily Consumption", f"{df['consumption'].mean():.2f} kWh/day")
        with col4:
            st.metric("Std Dev", f"{df['consumption'].std():.2f} kWh/day")
        
        st.markdown("---")
        
        # Visualization options
        st.subheader("Visualizations")
        viz_option = st.selectbox("Select Visualization", [
            "Consumption Distribution",
            "Time Series Trends",
            "Daily Patterns",
            "Weekly Patterns",
            "Monthly Trends"
        ])
        
        if viz_option == "Consumption Distribution":
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(df['consumption'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
            ax.set_title('Distribution of Daily Electricity Consumption', fontsize=14, fontweight='bold')
            ax.set_xlabel('Consumption (kWh/day)')
            ax.set_ylabel('Frequency')
            ax.axvline(df['consumption'].mean(), color='red', linestyle='--', 
                      label=f'Mean: {df["consumption"].mean():.2f} kWh/day')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            
        elif viz_option == "Time Series Trends":
            fig, ax = plt.subplots(figsize=(14, 6))
            ax.plot(df['date'], df['consumption'], linewidth=1, alpha=0.7, color='steelblue')
            ax.set_title('Daily Electricity Consumption Over Time', fontsize=14, fontweight='bold')
            ax.set_xlabel('Date')
            ax.set_ylabel('Consumption (kWh/day)')
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            st.pyplot(fig)
            
        elif viz_option == "Daily Patterns":
            df['day_of_week'] = df['date'].dt.dayofweek
            daily_avg = df.groupby('day_of_week')['consumption'].mean()
            day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
            
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.bar(range(7), daily_avg.values, color='steelblue', alpha=0.7)
            ax.set_title('Average Consumption by Day of Week', fontsize=14, fontweight='bold')
            ax.set_xlabel('Day of Week')
            ax.set_ylabel('Average Consumption (kWh/day)')
            ax.set_xticks(range(7))
            ax.set_xticklabels(day_names)
            ax.grid(True, alpha=0.3, axis='y')
            st.pyplot(fig)
            
        elif viz_option == "Weekly Patterns":
            df['week'] = df['date'].dt.isocalendar().week
            df['year'] = df['date'].dt.year
            weekly_avg = df.groupby(['year', 'week'])['consumption'].mean().reset_index()
            
            fig, ax = plt.subplots(figsize=(14, 6))
            ax.plot(range(len(weekly_avg)), weekly_avg['consumption'], linewidth=2, color='steelblue')
            ax.set_title('Average Weekly Consumption Over Time', fontsize=14, fontweight='bold')
            ax.set_xlabel('Week Number')
            ax.set_ylabel('Average Consumption (kWh/day)')
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            
        elif viz_option == "Monthly Trends":
            df['month'] = df['date'].dt.to_period('M').dt.to_timestamp()
            monthly_avg = df.groupby('month')['consumption'].mean()
            
            fig, ax = plt.subplots(figsize=(14, 6))
            ax.plot(monthly_avg.index, monthly_avg.values, linewidth=2, marker='o', color='steelblue')
            ax.set_title('Average Monthly Consumption', fontsize=14, fontweight='bold')
            ax.set_xlabel('Month')
            ax.set_ylabel('Average Consumption (kWh/day)')
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        # Data table
        st.markdown("---")
        st.subheader("Data Preview")
        st.dataframe(df.head(100), use_container_width=True)
        
        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download Full Dataset (CSV)",
            data=csv,
            file_name="daily_consumption_data.csv",
            mime="text/csv"
        )

# Model Prediction Page
elif page == "Model Prediction":
    st.header("🔮 Consumption Forecasting")
    
    model, feature_cols, scaler = load_model_files()
    df = load_data()
    
    if model is None or feature_cols is None or scaler is None:
        st.error("""
        **Model not found!** 
        
        Please run the Jupyter notebook (`electricity_consumption_forecasting.ipynb`) first to train and save the model.
        The model files should be saved in the `models/` directory:
        - `catboost_electricity_model.cbm`
        - `feature_columns.pkl`
        - `feature_scaler_selected.pkl`
        """)
    elif df is not None:
        # Display recent data
        st.subheader("Recent Consumption Data")
        recent_data = df.tail(30)[['date', 'consumption']]
        st.dataframe(recent_data, use_container_width=True)
        
        st.markdown("---")
        
        # Prediction section
        st.subheader("Generate Forecast")
        
        col1, col2 = st.columns(2)
        with col1:
            forecast_days = st.slider("Number of Days to Forecast", 1, 30, 7)
        with col2:
            show_historical = st.checkbox("Show Historical Data", value=True)
        
        if st.button("Generate Prediction", type="primary"):
            with st.spinner("Generating predictions..."):
                try:
                    daily_data = df.copy()
                    historical_consumption = list(daily_data['consumption'].values)
                    predictions = []
                    future_dates = []
                    
                    for i in range(forecast_days):
                        last_date = daily_data['date'].iloc[-1]
                        next_date = last_date + pd.DateOffset(days=i+1)
                        future_dates.append(next_date)
                        
                        # Create features
                        features = create_features_for_prediction(daily_data, next_date, historical_consumption, predictions)
                        
                        # Fill missing features
                        for feat in feature_cols:
                            if feat not in features:
                                if feat in daily_data.columns:
                                    features[feat] = daily_data[feat].iloc[-1] if len(daily_data) > 0 else 0
                                else:
                                    features[feat] = 0.0
                        
                        # Create DataFrame with features in correct order
                        X_pred_dict = {feat: features.get(feat, 0.0) for feat in feature_cols}
                        X_pred_df = pd.DataFrame([X_pred_dict])[feature_cols]
                        
                        # Scale features
                        X_pred_scaled = pd.DataFrame(
                            scaler.transform(X_pred_df),
                            columns=feature_cols,
                            index=X_pred_df.index
                        )
                        
                        # Make prediction
                        pred = model.predict(X_pred_scaled)[0]
                        predictions.append(pred)
                    
                    # Create results dataframe
                    results_df = pd.DataFrame({
                        'Date': future_dates,
                        'Predicted Consumption (kWh/day)': predictions
                    })
                    
                    # Display results
                    st.success("✅ Predictions generated successfully!")
                    
                    # Metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Average Predicted", f"{np.mean(predictions):.2f} kWh/day")
                    with col2:
                        st.metric("Min Predicted", f"{np.min(predictions):.2f} kWh/day")
                    with col3:
                        st.metric("Max Predicted", f"{np.max(predictions):.2f} kWh/day")
                    
                    # Results table
                    st.subheader("Forecast Results")
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Visualization
                    st.subheader("Forecast Visualization")
                    fig, ax = plt.subplots(figsize=(14, 8))
                    
                    if show_historical:
                        # Plot historical data (sample every 7 days for clarity)
                        sample_indices = range(0, len(daily_data), 7)
                        ax.plot(daily_data['date'].iloc[sample_indices], daily_data['consumption'].iloc[sample_indices], 
                               label='Historical Data (sampled)', linewidth=1, color='steelblue', alpha=0.7)
                    
                    # Plot predictions
                    ax.plot(future_dates, predictions, label='Forecasted Consumption', 
                           linewidth=2, color='red', marker='o', markersize=6)
                    
                    if show_historical:
                        ax.axvline(x=daily_data['date'].iloc[-1], color='gray', linestyle=':', linewidth=2, 
                                 label='Prediction Start')
                    
                    ax.set_title('Daily Electricity Consumption Forecast', fontsize=16, fontweight='bold')
                    ax.set_xlabel('Date', fontsize=12)
                    ax.set_ylabel('Consumption (kWh/day)', fontsize=12)
                    ax.legend(fontsize=11)
                    ax.grid(True, alpha=0.3)
                    plt.xticks(rotation=45)
                    st.pyplot(fig)
                    
                    # Download predictions
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="Download Predictions (CSV)",
                        data=csv,
                        file_name="daily_consumption_forecast.csv",
                        mime="text/csv"
                    )
                    
                except Exception as e:
                    st.error(f"Error generating predictions: {str(e)}")
                    st.exception(e)

# Model Explainability Page
elif page == "Model Explainability":
    st.header("🔍 Model Explainability")
    
    model, feature_cols, scaler = load_model_files()
    df = load_data()
    
    if model is None or feature_cols is None:
        st.error("Model not found! Please run the notebook first.")
    elif df is not None:
        st.subheader("Feature Importance")
        
        # Load feature importance if available
        if os.path.exists('models/feature_importance.csv'):
            feature_importance = pd.read_csv('models/feature_importance.csv')
            
            # Display top features
            st.write("**Top 15 Most Important Features:**")
            st.dataframe(feature_importance.head(15), use_container_width=True)
            
            # Visualization
            fig, ax = plt.subplots(figsize=(12, 8))
            top_features = feature_importance.head(15)
            ax.barh(range(len(top_features)), top_features['importance'].values)
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features['feature'].values)
            ax.set_xlabel('Importance', fontsize=12)
            ax.set_title('Top 15 Feature Importance (CatBoost)', fontsize=14, fontweight='bold')
            ax.invert_yaxis()
            ax.grid(True, alpha=0.3, axis='x')
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.warning("Feature importance file not found. Please run the notebook to generate it.")
        
        st.markdown("---")
        st.subheader("SHAP Values")
        st.write("""
        SHAP (SHapley Additive exPlanations) values explain the output of the model by showing 
        the contribution of each feature to the prediction.
        """)
        
        if st.button("Generate SHAP Explanation", type="primary"):
            with st.spinner("Computing SHAP values (this may take a moment)..."):
                try:
                    # Prepare sample data
                    daily_data = df.copy()
                    last_date = daily_data['date'].iloc[-1]
                    next_date = last_date + pd.DateOffset(days=1)
                    historical_consumption = list(daily_data['consumption'].values)
                    
                    # Create features
                    features = create_features_for_prediction(daily_data, next_date, historical_consumption, [])
                    
                    # Fill missing features
                    for feat in feature_cols:
                        if feat not in features:
                            if feat in daily_data.columns:
                                features[feat] = daily_data[feat].iloc[-1] if len(daily_data) > 0 else 0
                            else:
                                features[feat] = 0.0
                    
                    X_sample_dict = {feat: features.get(feat, 0.0) for feat in feature_cols}
                    X_sample = pd.DataFrame([X_sample_dict])[feature_cols]
                    
                    # Scale features
                    X_sample_scaled = pd.DataFrame(
                        scaler.transform(X_sample),
                        columns=feature_cols,
                        index=X_sample.index
                    )
                    
                    # Create SHAP explainer
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(X_sample_scaled)
                    
                    # Summary plot
                    st.write("**SHAP Summary Plot:**")
                    fig, ax = plt.subplots(figsize=(12, 8))
                    shap.summary_plot(shap_values, X_sample_scaled, plot_type="bar", show=False)
                    plt.title('SHAP Feature Importance Summary', fontsize=14, fontweight='bold')
                    plt.tight_layout()
                    st.pyplot(fig)
                    
                    # Display SHAP values
                    st.write("**SHAP Values for Current Prediction:**")
                    shap_df = pd.DataFrame({
                        'Feature': feature_cols,
                        'SHAP Value': shap_values[0]
                    }).sort_values('SHAP Value', key=abs, ascending=False)
                    st.dataframe(shap_df, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error computing SHAP values: {str(e)}")
                    st.exception(e)

# About Page
elif page == "About":
    st.header("📖 About This Project")
    
    st.markdown("""
    ### Project Overview
    
    This project implements a **CatBoost (Categorical Boosting)** model for forecasting 
    residential electricity consumption in Sri Lanka using high-resolution smart meter data. 
    The system addresses critical challenges in power grid management and energy planning.
    
    ### Problem Statement
    
    Sri Lanka faces significant challenges in electricity grid management:
    - **Demand Forecasting**: Accurate prediction of daily electricity demand is crucial for grid stability
    - **Resource Planning**: Efficient allocation of power generation resources
    - **Cost Management**: Optimizing energy costs for both utilities and consumers
    - **Renewable Integration**: Supporting the integration of renewable energy sources
    
    ### Solution
    
    We developed a CatBoost-based forecasting system that:
    - Analyzes historical consumption patterns from smart meter data
    - Uses advanced feature engineering (daily patterns, lag features, rolling statistics, cyclical encoding)
    - Predicts future daily consumption with high accuracy
    - Provides actionable insights for energy management
    - Offers explainability through SHAP values
    
    ### Technical Details
    
    **Model Architecture:**
    - **Type**: CatBoost (Categorical Boosting)
    - **Algorithm**: Gradient Boosting Decision Tree
    - **Features**: 20 selected features including time-based, lag (1, 2, 3, 7, 14, 30 days), 
      rolling statistics (7, 14, 30 days), cyclical encoding, day-of-week patterns, 
      week-over-week changes, and trend features
    - **Preprocessing**: RobustScaler for feature normalization
    - **Loss Function**: RMSE (Root Mean Squared Error)
    - **Regularization**: Strong L2 regularization (20), shallow trees (depth=3), feature sampling (RSM=0.6)
    
    **Data:**
    - **Source**: Smart Meter Data (6-hour interval readings)
    - **Format**: Daily aggregated consumption data (700+ days)
    - **Preprocessing**: Aggregation, feature engineering, normalization, temporal splitting
    
    **Evaluation Metrics:**
    - RMSE (Root Mean Squared Error)
    - MAE (Mean Absolute Error)
    - R² (Coefficient of Determination)
    - MAPE (Mean Absolute Percentage Error)
    
    ### Why CatBoost?
    
    CatBoost was selected because:
    - **Not covered in lectures**: Excluded algorithms include Linear/Logistic Regression, Naive Bayes, 
      KNN, SVR, SVM, XGBoost, Decision Tree, Random Forest, LightGBM
    - **Excellent performance**: State-of-the-art performance on tabular data
    - **Robust to overfitting**: Built-in strong regularization mechanisms
    - **Feature importance**: Built-in feature importance for explainability
    - **Handles time series**: Works well with engineered time series features
    - **Daily granularity**: Better captures daily patterns and weekly cycles
    
    ### Real-World Applications
    
    1. **Grid Management**: Predict daily demand to optimize power generation schedules
    2. **Energy Planning**: Forecast consumption for infrastructure planning
    3. **Cost Optimization**: Help utilities and consumers manage energy costs
    4. **Renewable Integration**: Support better integration of solar and wind energy
    5. **Demand Response**: Enable demand-side management strategies
    
    ### Impact on Sri Lanka
    
    This system contributes to:
    - **Grid Stability**: Improved daily demand forecasting reduces grid instability
    - **Cost Reduction**: Better planning reduces energy waste and costs
    - **Sustainability**: Supports renewable energy integration
    - **Economic Growth**: Reliable power supply supports economic development
    - **Energy Security**: Better planning improves energy security
    
    ### Future Enhancements
    
    - Include external features (temperature, holidays, economic indicators)
    - Implement multi-step ahead forecasting with confidence intervals
    - Add household-specific models
    - Incorporate real-time smart meter data for live predictions
    - Develop ensemble methods for improved accuracy
    
    ### Technology Stack
    
    - **Python**: Core programming language
    - **CatBoost**: Gradient boosting framework
    - **Pandas**: Data manipulation
    - **NumPy**: Numerical computations
    - **Matplotlib/Seaborn**: Data visualization
    - **Streamlit**: Web application framework
    - **Scikit-learn**: Data preprocessing and metrics
    - **SHAP**: Model explainability
    
    ### Contact & Support
    
    For questions or issues, please refer to the project documentation or contact the development team.
    
    ---
    
    **Note**: This is an academic/research project focused on solving real-world energy challenges in Sri Lanka.
    """)

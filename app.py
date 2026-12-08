"""
Ames Housing Dataset - Real Estate Price Prediction (Full-Stack Web App)
Course: COMP6140001 / Data Mining (BINUS University)

Knowledge Discovery in Databases (KDD) & Interactive Web Frontend:
1. Data Selection & Ingestion
2. Data Preprocessing (Outlier Removal, Neighborhood Imputation)
3. Feature Engineering & Log Transformation
4. 5-Model Regression Training (Linear, Ridge, Decision Tree, Random Forest, Gradient Boosting)
5. Interactive Streamlit Interface (Live Valuation Predictor & Model Analytics)
"""

import os
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Regression Models
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Evaluation Metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error

# Configuration
SEED = 42
np.random.seed(SEED)

# Page Setup
st.set_page_config(
    page_title="Ames Housing Real Estate Predictor",
    page_icon="🏡",
    layout="wide"
)

# ==============================================================================
# STEP 1: DATA SELECTION & INGESTION
# ==============================================================================
@st.cache_data
def load_data(file_path="AmesHousing.csv"):
    """Loads dataset from local file, downloads public mirror, or creates synthetic fallback."""
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
    elif os.path.exists("train.csv"):
        df = pd.read_csv("train.csv")
    else:
        url = "https://raw.githubusercontent.com/SelvaPrabhakaran/datasets/master/AmesHousing.csv"
        try:
            urllib.request.urlretrieve(url, "AmesHousing.csv")
            df = pd.read_csv("AmesHousing.csv")
        except Exception:
            df = generate_synthetic_ames_data()
    return df

def generate_synthetic_ames_data(n_samples=1000):
    """Generates synthetic dataset structured identically to Ames Housing."""
    neighborhoods = ['NAmes', 'CollgCr', 'OldTown', 'Edwards', 'Somerst', 'NridgHt', 'StoneBr']
    data = {
        'Order': np.arange(1, n_samples + 1),
        'MSSubClass': np.random.choice([20, 30, 60, 70, 120], size=n_samples),
        'Overall Qual': np.random.randint(1, 11, size=n_samples),
        'Gr Liv Area': np.random.normal(1500, 500, n_samples).clip(600, 4500),
        'Total Bsmt SF': np.random.normal(1000, 400, n_samples).clip(0, 3000),
        'Lot Frontage': np.random.normal(70, 20, n_samples).clip(20, 150),
        'Year Built': np.random.randint(1920, 2010, size=n_samples),
        'Full Bath': np.random.randint(1, 4, size=n_samples),
        'Garage Area': np.random.normal(450, 150, n_samples).clip(0, 1200),
        'Neighborhood': np.random.choice(neighborhoods, size=n_samples),
        'Kitchen Qual': np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po'], size=n_samples),
        'Exter Qual': np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po'], size=n_samples)
    }
    base_price = (data['Gr Liv Area'] * 85 + 
                  data['Overall Qual'] * 16000 + 
                  data['Total Bsmt SF'] * 45 + 
                  (data['Year Built'] - 1900) * 550 + 
                  data['Garage Area'] * 55 + 
                  np.random.normal(0, 18000, n_samples))
    data['SalePrice'] = np.clip(base_price, 35000, 750000)
    return pd.DataFrame(data)

# ==============================================================================
# STEP 2 & 3: PREPROCESSING & TRANSFORMATION
# ==============================================================================
def preprocess_data(df):
    """Executes cleaning, outlier removal, and neighborhood-based imputation."""
    df = df.copy()
    df.columns = [c.replace(' ', '') for c in df.columns]
    target_col = 'SalePrice'

    cols_to_drop = [c for c in ['Order', 'PID', 'Id'] if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    if 'GrLivArea' in df.columns:
        outlier_mask = (df['GrLivArea'] > 4000) & (df[target_col] < 300000)
        df = df[~outlier_mask].reset_index(drop=True)

    for cat_num_col in ['MSSubClass', 'MoSold', 'YrSold']:
        if cat_num_col in df.columns:
            df[cat_num_col] = df[cat_num_col].astype(str)

    if 'LotFrontage' in df.columns and 'Neighborhood' in df.columns:
        df['LotFrontage'] = df.groupby('Neighborhood')['LotFrontage'].transform(
            lambda x: x.fillna(x.median())
        )

    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y

# ==============================================================================
# STEP 4: MODEL TRAINING PIPELINE
# ==============================================================================
@st.cache_resource
def train_pipeline():
    """Trains 5 regression models and returns fitted pipelines & metric outputs."""
    raw_df = load_data()
    X, y = preprocess_data(raw_df)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)
    
    num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X_train.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

    num_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='None')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ])

    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    encoded_cat_names = preprocessor.named_transformers_['cat']['encoder'].get_feature_names_out(cat_cols)
    feature_names = num_cols + list(encoded_cat_names)

    y_train_log = np.log1p(y_train)
    y_test_actual = y_test.values

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0, random_state=SEED),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=8, min_samples_split=10, random_state=SEED),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=15, random_state=SEED, n_jobs=-1),
        "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=SEED)
    }

    results = []
    fitted_models = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    for name, model in models.items():
        cv_scores = np.sqrt(-cross_val_score(model, X_train_trans, y_train_log, scoring='neg_mean_squared_error', cv=kf))
        mean_cv_rmse = np.mean(cv_scores)

        model.fit(X_train_trans, y_train_log)
        fitted_models[name] = model

        y_pred_log = model.predict(X_test_trans)
        y_pred = np.expm1(y_pred_log)

        rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred))
        mae = mean_absolute_error(y_test_actual, y_pred)
        r2 = r2_score(y_test_actual, y_pred)
        mape = mean_absolute_percentage_error(y_test_actual, y_pred) * 100

        results.append({
            'Model': name,
            'CV RMSE (log)': round(mean_cv_rmse, 4),
            'Test RMSE ($)': round(rmse, 2),
            'Test MAE ($)': round(mae, 2),
            'Test R²': round(r2, 4),
            'Test MAPE (%)': round(mape, 2)
        })

    results_df = pd.DataFrame(results).sort_values(by='Test RMSE ($)').reset_index(drop=True)
    return results_df, fitted_models, preprocessor, X, X_test_trans, y_test_actual, feature_names

# Initialize Pipeline
results_df, fitted_models, preprocessor, X_template, X_test_trans, y_test_actual, feature_names = train_pipeline()

# ==============================================================================
# STEP 5: STREAMLIT WEB INTERFACE
# ==============================================================================
st.title("🏡 Ames Housing Real Estate Price Predictor")
st.markdown("**Course:** COMP6140001 - Data Mining | **Institution:** BINUS University")
st.divider()

tab1, tab2 = st.tabs(["🎯 Interactive Valuation Predictor", "📊 Model Analytics & Evaluation Dashboard"])

# TAB 1: VALUATION PREDICTOR
with tab1:
    st.header("Property Valuation Simulator")
    st.write("Adjust property features to simulate market valuation predictions across trained regression models.")
    
    col_input, col_output = st.columns([1, 1.2], gap="large")
    
    with col_input:
        st.subheader("Property Characteristics")
        
        overall_qual = st.slider("Overall Quality Rating (1 = Poor, 10 = Very Excellent)", 1, 10, 7)
        gr_liv_area = st.number_input("Above Grade Living Area (sq ft)", min_value=500, max_value=5000, value=1700, step=50)
        total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", min_value=0, max_value=3000, value=950, step=50)
        year_built = st.slider("Year Built", 1900, 2010, 2003)
        garage_area = st.slider("Garage Area (sq ft)", 0, 1400, 500, step=25)
        full_bath = st.selectbox("Full Bathrooms", [1, 2, 3, 4], index=1)
        
        neighborhood_options = sorted(X_template['Neighborhood'].dropna().unique().tolist()) if 'Neighborhood' in X_template.columns else ['CollgCr', 'OldTown', 'Edwards']
        neighborhood = st.selectbox("Neighborhood Location", neighborhood_options)

    with col_output:
        st.subheader("Market Valuation Output")
        
        # Build Single Sample Input DataFrame matching training schema
        input_dict = {col: [X_template[col].median()] if X_template[col].dtype in ['int64', 'float64'] else [X_template[col].mode()[0]] for col in X_template.columns}
        
        # Overlay User Inputs
        input_dict['OverallQual'] = [overall_qual]
        input_dict['GrLivArea'] = [gr_liv_area]
        input_dict['TotalBsmtSF'] = [total_bsmt_sf]
        input_dict['YearBuilt'] = [year_built]
        input_dict['GarageArea'] = [garage_area]
        input_dict['FullBath'] = [full_bath]
        input_dict['Neighborhood'] = [neighborhood]
        
        sample_df = pd.DataFrame(input_dict)
        sample_trans = preprocessor.transform(sample_df)
        
        # Generate Predictions Across All 5 Models
        predictions = {}
        for model_name, model_obj in fitted_models.items():
            pred_log = model_obj.predict(sample_trans)
            predictions[model_name] = np.expm1(pred_log)[0]
            
        best_model_name = results_df.iloc[0]['Model']
        best_price = predictions[best_model_name]
        
        # Main Metric Card
        st.metric(
            label=f"Estimated Market Value ({best_model_name})",
            value=f"${best_price:,.2f}"
        )
        st.success(f"Top-performing model (**{best_model_name}**) achieves an $R^2$ score of **{results_df.iloc[0]['Test R²']}** on holdout test data.")
        
        # 5-Model Valuation Breakdown Table
        st.subheader("5-Model Pricing Comparison")
        comp_df = pd.DataFrame([
            {"Model": name, "Predicted Price ($)": f"${price:,.2f}"}
            for name, price in predictions.items()
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

# TAB 2: MODEL ANALYTICS & EVALUATION
with tab2:
    st.header("KDD Model Performance & Interpretation")
    
    st.subheader("Model Evaluation Summary Table")
    st.dataframe(results_df, use_container_width=True, hide_index=True)
    st.caption("Metrics evaluated on holdout test set (20% split) and 5-Fold Cross Validation.")
    
    st.divider()
    
    col_plot1, col_plot2 = st.columns(2)
    
    with col_plot1:
        st.subheader("Model Comparison (RMSE & R²)")
        fig1, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        
        sns.barplot(data=results_df, x='Test RMSE ($)', y='Model', ax=axes[0], hue='Model', palette='Blues_r')
        axes[0].set_title('Test RMSE ($) - Lower is Better')
        axes[0].set_xlabel('RMSE ($)')
        if axes[0].get_legend(): axes[0].get_legend().remove()

        sns.barplot(data=results_df, x='Test R²', y='Model', ax=axes[1], hue='Model', palette='Greens_r')
        axes[1].set_title('Test R² Score - Higher is Better')
        axes[1].set_xlabel('R² Score')
        axes[1].set_xlim(0, 1.0)
        if axes[1].get_legend(): axes[1].get_legend().remove()

        plt.tight_layout()
        st.pyplot(fig1)

    with col_plot2:
        st.subheader("Top 15 Predictive Property Features")
        tree_model_name = "Gradient Boosting Regressor" if "Gradient Boosting Regressor" in fitted_models else "Random Forest Regressor"
        if tree_model_name in fitted_models and hasattr(fitted_models[tree_model_name], 'feature_importances_'):
            importances = fitted_models[tree_model_name].feature_importances_
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values(by='Importance', ascending=False).head(15)

            fig2, ax2 = plt.subplots(figsize=(8, 4.5))
            sns.barplot(data=importance_df, x='Importance', y='Feature', hue='Feature', palette='viridis', ax=ax2)
            ax2.set_title(f'Top Features ({tree_model_name})')
            ax2.set_xlabel('Relative Importance Score')
            if ax2.get_legend(): ax2.get_legend().remove()
            plt.tight_layout()
            st.pyplot(fig2)
            
    # Residual Plot Section
    st.divider()
    st.subheader(f"Residual Analysis ({best_model_name})")
    
    best_model_obj = fitted_models[best_model_name]
    y_pred_log_test = best_model_obj.predict(X_test_trans)
    y_pred_test = np.expm1(y_pred_log_test)
    residuals = y_test_actual - y_pred_test

    fig3, ax3 = plt.subplots(figsize=(10, 4))
    ax3.scatter(y_pred_test, residuals, alpha=0.5, color='#2b5c8f', edgecolors='k', linewidth=0.5)
    ax3.axhline(0, color='red', linestyle='--', linewidth=1.5)
    ax3.set_title(f'Residual Errors vs Predicted Price ({best_model_name})')
    ax3.set_xlabel('Predicted SalePrice ($)')
    ax3.set_ylabel('Residual Error ($)')
    ax3.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    st.pyplot(fig3)
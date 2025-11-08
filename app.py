"""
Streamlit web interface for multivariate time series analysis.

This module provides an interactive web interface for exploring time series data,
running analyses, and visualizing results.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Any
import logging
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.analysis import MultivariateTimeSeriesAnalyzer
from src.data_utils import TimeSeriesGenerator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Multivariate Time Series Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        margin-top: 2rem;
        margin-bottom: 1rem;
        color: #2c3e50;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
    .warning-message {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #ffeaa7;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analyzer' not in st.session_state:
    st.session_state.analyzer = None
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False


def create_time_series_plot(data: pd.DataFrame, title: str = "Time Series") -> go.Figure:
    """Create an interactive time series plot."""
    fig = go.Figure()
    
    for col in data.columns:
        fig.add_trace(go.Scatter(
            x=data.index,
            y=data[col],
            mode='lines',
            name=col,
            line=dict(width=2)
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode='x unified',
        template="plotly_white"
    )
    
    return fig


def create_correlation_heatmap(data: pd.DataFrame) -> go.Figure:
    """Create an interactive correlation heatmap."""
    corr_matrix = data.corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=np.round(corr_matrix.values, 2),
        texttemplate="%{text}",
        textfont={"size": 10},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title="Correlation Matrix",
        template="plotly_white"
    )
    
    return fig


def create_forecast_plot(historical_data: pd.DataFrame, forecasts: Dict[str, pd.DataFrame]) -> go.Figure:
    """Create an interactive forecast plot."""
    fig = make_subplots(
        rows=len(historical_data.columns),
        cols=1,
        subplot_titles=historical_data.columns,
        vertical_spacing=0.1
    )
    
    colors = px.colors.qualitative.Set1
    
    for i, col in enumerate(historical_data.columns):
        # Historical data
        fig.add_trace(
            go.Scatter(
                x=historical_data.index,
                y=historical_data[col],
                mode='lines',
                name=f'{col} (Historical)',
                line=dict(color='blue', width=2),
                showlegend=(i == 0)
            ),
            row=i+1, col=1
        )
        
        # Forecasts
        for j, (model_name, forecast) in enumerate(forecasts.items()):
            if col in forecast.columns:
                fig.add_trace(
                    go.Scatter(
                        x=forecast.index,
                        y=forecast[col],
                        mode='lines',
                        name=f'{col} ({model_name})',
                        line=dict(color=colors[j % len(colors)], width=2, dash='dash'),
                        showlegend=(i == 0)
                    ),
                    row=i+1, col=1
                )
    
    fig.update_layout(
        title="Forecast Comparison",
        height=300 * len(historical_data.columns),
        template="plotly_white"
    )
    
    return fig


def create_anomaly_plot(data: pd.DataFrame, anomalies: Dict[str, pd.DataFrame]) -> go.Figure:
    """Create an interactive anomaly plot."""
    fig = make_subplots(
        rows=len(data.columns),
        cols=1,
        subplot_titles=data.columns,
        vertical_spacing=0.1
    )
    
    for i, col in enumerate(data.columns):
        # Time series
        fig.add_trace(
            go.Scatter(
                x=data.index,
                y=data[col],
                mode='lines',
                name=f'{col}',
                line=dict(color='blue', width=2),
                showlegend=(i == 0)
            ),
            row=i+1, col=1
        )
        
        # Anomalies
        for method_name, anomaly_data in anomalies.items():
            if 'is_anomaly' in anomaly_data.columns:
                anomaly_mask = anomaly_data['is_anomaly']
                anomaly_points = data[anomaly_mask]
                
                if len(anomaly_points) > 0:
                    fig.add_trace(
                        go.Scatter(
                            x=anomaly_points.index,
                            y=anomaly_points[col],
                            mode='markers',
                            name=f'Anomalies ({method_name})',
                            marker=dict(color='red', size=8, symbol='x'),
                            showlegend=(i == 0)
                        ),
                        row=i+1, col=1
                    )
    
    fig.update_layout(
        title="Anomaly Detection Results",
        height=300 * len(data.columns),
        template="plotly_white"
    )
    
    return fig


def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">📈 Multivariate Time Series Analysis</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Configuration")
    
    # Data source selection
    st.sidebar.markdown("### Data Source")
    use_real_data = st.sidebar.checkbox("Use Real Data (requires yfinance)", value=False)
    
    if use_real_data:
        data_source = st.sidebar.text_input("Stock Symbol", value="GOOG")
    else:
        data_source = None
    
    # Date range
    st.sidebar.markdown("### Date Range")
    col1, col2 = st.sidebar.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=pd.to_datetime("2020-01-01").date())
    with col2:
        end_date = st.date_input("End Date", value=pd.to_datetime("2023-01-01").date())
    
    # Analysis parameters
    st.sidebar.markdown("### Analysis Parameters")
    forecast_steps = st.sidebar.slider("Forecast Steps", min_value=5, max_value=100, value=30)
    
    # Model selection
    st.sidebar.markdown("### Forecasting Models")
    var_model = st.sidebar.checkbox("VAR", value=True)
    arima_model = st.sidebar.checkbox("ARIMA", value=True)
    prophet_model = st.sidebar.checkbox("Prophet", value=False)
    lstm_model = st.sidebar.checkbox("LSTM", value=False)
    
    # Anomaly detection methods
    st.sidebar.markdown("### Anomaly Detection")
    statistical_detector = st.sidebar.checkbox("Statistical", value=True)
    isolation_forest = st.sidebar.checkbox("Isolation Forest", value=True)
    autoencoder = st.sidebar.checkbox("Autoencoder", value=False)
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["Data Overview", "Forecasting", "Anomaly Detection", "Analysis Results"])
    
    with tab1:
        st.markdown('<h2 class="section-header">Data Overview</h2>', unsafe_allow_html=True)
        
        # Load data button
        if st.button("Load Data", type="primary"):
            with st.spinner("Loading data..."):
                try:
                    analyzer = MultivariateTimeSeriesAnalyzer(
                        use_real_data=use_real_data,
                        data_source=data_source,
                        random_state=42
                    )
                    
                    data = analyzer.load_data(
                        start_date=str(start_date),
                        end_date=str(end_date)
                    )
                    
                    st.session_state.analyzer = analyzer
                    st.session_state.data_loaded = True
                    
                    st.success("Data loaded successfully!")
                    
                except Exception as e:
                    st.error(f"Error loading data: {str(e)}")
        
        # Display data if loaded
        if st.session_state.data_loaded and st.session_state.analyzer:
            analyzer = st.session_state.analyzer
            data = analyzer.raw_data
            
            # Data info
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Observations", len(data))
            with col2:
                st.metric("Variables", len(data.columns))
            with col3:
                st.metric("Date Range", f"{(data.index.max() - data.index.min()).days} days")
            with col4:
                st.metric("Missing Values", data.isnull().sum().sum())
            
            # Data preview
            st.markdown("### Data Preview")
            st.dataframe(data.head(10), use_container_width=True)
            
            # Time series plot
            st.markdown("### Time Series Visualization")
            fig = create_time_series_plot(data, "Multivariate Time Series Data")
            st.plotly_chart(fig, use_container_width=True)
            
            # Correlation matrix
            if len(data.columns) > 1:
                st.markdown("### Correlation Matrix")
                corr_fig = create_correlation_heatmap(data)
                st.plotly_chart(corr_fig, use_container_width=True)
            
            # Data statistics
            st.markdown("### Data Statistics")
            st.dataframe(data.describe(), use_container_width=True)
    
    with tab2:
        st.markdown('<h2 class="section-header">Forecasting Analysis</h2>', unsafe_allow_html=True)
        
        if not st.session_state.data_loaded:
            st.warning("Please load data first in the Data Overview tab.")
        else:
            # Run forecasting analysis
            if st.button("Run Forecasting Analysis", type="primary"):
                with st.spinner("Running forecasting analysis..."):
                    try:
                        analyzer = st.session_state.analyzer
                        
                        # Preprocess data
                        processed_data = analyzer.preprocess_data()
                        
                        # Select models
                        models = []
                        if var_model:
                            models.append('var')
                        if arima_model:
                            models.append('arima')
                        if prophet_model:
                            models.append('prophet')
                        if lstm_model:
                            models.append('lstm')
                        
                        if not models:
                            st.error("Please select at least one forecasting model.")
                        else:
                            # Fit models
                            analyzer.fit_forecasters(models=models)
                            
                            # Generate forecasts
                            forecasts = analyzer.generate_forecasts(steps=forecast_steps)
                            
                            st.session_state.analysis_results = {
                                'forecasts': forecasts,
                                'processed_data': processed_data
                            }
                            
                            st.success(f"Forecasting analysis completed! Generated forecasts using {len(forecasts)} models.")
                    
                    except Exception as e:
                        st.error(f"Error in forecasting analysis: {str(e)}")
            
            # Display forecasts
            if st.session_state.analysis_results and 'forecasts' in st.session_state.analysis_results:
                forecasts = st.session_state.analysis_results['forecasts']
                processed_data = st.session_state.analysis_results['processed_data']
                
                st.markdown("### Forecast Results")
                
                # Forecast plot
                forecast_fig = create_forecast_plot(processed_data, forecasts)
                st.plotly_chart(forecast_fig, use_container_width=True)
                
                # Forecast table
                st.markdown("### Forecast Values")
                for model_name, forecast in forecasts.items():
                    st.markdown(f"**{model_name.upper()} Model:**")
                    st.dataframe(forecast.tail(10), use_container_width=True)
    
    with tab3:
        st.markdown('<h2 class="section-header">Anomaly Detection</h2>', unsafe_allow_html=True)
        
        if not st.session_state.data_loaded:
            st.warning("Please load data first in the Data Overview tab.")
        else:
            # Run anomaly detection
            if st.button("Run Anomaly Detection", type="primary"):
                with st.spinner("Running anomaly detection..."):
                    try:
                        analyzer = st.session_state.analyzer
                        
                        # Preprocess data if not done
                        if not hasattr(analyzer, 'processed_data') or analyzer.processed_data is None:
                            processed_data = analyzer.preprocess_data()
                        else:
                            processed_data = analyzer.processed_data
                        
                        # Select methods
                        methods = []
                        if statistical_detector:
                            methods.append('statistical')
                        if isolation_forest:
                            methods.append('isolation_forest')
                        if autoencoder:
                            methods.append('autoencoder')
                        
                        if not methods:
                            st.error("Please select at least one anomaly detection method.")
                        else:
                            # Fit detectors
                            analyzer.fit_anomaly_detectors(methods=methods)
                            
                            # Detect anomalies
                            anomalies = analyzer.detect_anomalies()
                            
                            if 'anomaly_results' not in st.session_state.analysis_results:
                                st.session_state.analysis_results = {}
                            
                            st.session_state.analysis_results['anomalies'] = anomalies
                            
                            st.success(f"Anomaly detection completed! Used {len(anomalies)} methods.")
                    
                    except Exception as e:
                        st.error(f"Error in anomaly detection: {str(e)}")
            
            # Display anomalies
            if (st.session_state.analysis_results and 
                'anomalies' in st.session_state.analysis_results):
                
                anomalies = st.session_state.analysis_results['anomalies']
                processed_data = st.session_state.analysis_results['processed_data']
                
                st.markdown("### Anomaly Detection Results")
                
                # Anomaly plot
                anomaly_fig = create_anomaly_plot(processed_data, anomalies)
                st.plotly_chart(anomaly_fig, use_container_width=True)
                
                # Anomaly summary
                st.markdown("### Anomaly Summary")
                for method_name, anomaly_data in anomalies.items():
                    if 'is_anomaly' in anomaly_data.columns:
                        n_anomalies = anomaly_data['is_anomaly'].sum()
                        percentage = (n_anomalies / len(anomaly_data)) * 100
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric(f"{method_name.title()} Anomalies", n_anomalies)
                        with col2:
                            st.metric("Percentage", f"{percentage:.2f}%")
    
    with tab4:
        st.markdown('<h2 class="section-header">Analysis Results</h2>', unsafe_allow_html=True)
        
        if not st.session_state.data_loaded:
            st.warning("Please load data and run analyses first.")
        else:
            # Summary statistics
            if st.session_state.analyzer:
                analyzer = st.session_state.analyzer
                summary = analyzer.get_summary_statistics()
                
                st.markdown("### Summary Statistics")
                
                # Data info
                st.markdown("#### Data Information")
                col1, col2 = st.columns(2)
                with col1:
                    st.json(summary['data_info'])
                with col2:
                    st.json(summary['data_statistics'])
                
                # Model information
                if st.session_state.analysis_results:
                    st.markdown("#### Analysis Results")
                    
                    if 'forecasts' in st.session_state.analysis_results:
                        st.markdown("**Forecasting Models:**")
                        forecasts = st.session_state.analysis_results['forecasts']
                        for model_name in forecasts.keys():
                            st.write(f"- {model_name.upper()}")
                    
                    if 'anomalies' in st.session_state.analysis_results:
                        st.markdown("**Anomaly Detection Methods:**")
                        anomalies = st.session_state.analysis_results['anomalies']
                        for method_name in anomalies.keys():
                            st.write(f"- {method_name.title()}")
                
                # Download results
                st.markdown("### Download Results")
                
                if st.session_state.analysis_results:
                    # Create downloadable data
                    download_data = {}
                    
                    if 'forecasts' in st.session_state.analysis_results:
                        for model_name, forecast in st.session_state.analysis_results['forecasts'].items():
                            download_data[f'forecast_{model_name}'] = forecast
                    
                    if 'anomalies' in st.session_state.analysis_results:
                        for method_name, anomaly_data in st.session_state.analysis_results['anomalies'].items():
                            download_data[f'anomalies_{method_name}'] = anomaly_data
                    
                    # Create Excel file
                    if download_data:
                        with pd.ExcelWriter('analysis_results.xlsx', engine='openpyxl') as writer:
                            for sheet_name, df in download_data.items():
                                df.to_excel(writer, sheet_name=sheet_name)
                        
                        with open('analysis_results.xlsx', 'rb') as f:
                            st.download_button(
                                label="Download Results as Excel",
                                data=f.read(),
                                file_name="analysis_results.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                            )
    
    # Footer
    st.markdown("---")
    st.markdown(
        "**Multivariate Time Series Analysis Tool** | "
        "Built with Streamlit, Plotly, and advanced time series methods"
    )


if __name__ == "__main__":
    main()

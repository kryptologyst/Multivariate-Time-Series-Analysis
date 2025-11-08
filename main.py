"""
Modernized version of the original multivariate time series analysis script.

This script demonstrates the enhanced capabilities of the refactored package
while maintaining compatibility with the original functionality.
"""

import sys
import os
import logging
import warnings

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.analysis import MultivariateTimeSeriesAnalyzer
from src.config_manager import setup_logging, load_config

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Setup logging
setup_logging()

logger = logging.getLogger(__name__)


def main():
    """Main function demonstrating the enhanced multivariate time series analysis."""
    
    print("=" * 60)
    print("MULTIVARIATE TIME SERIES ANALYSIS")
    print("Enhanced Version with Modern Python Practices")
    print("=" * 60)
    
    # Load configuration
    config = load_config()
    
    # Initialize analyzer
    analyzer = MultivariateTimeSeriesAnalyzer(
        use_real_data=config.get('data.use_real_data', False),
        data_source=config.get('data.data_source', 'GOOG'),
        random_state=42
    )
    
    print("\n1. Loading Data...")
    data = analyzer.load_data(
        start_date=config.get('data.start_date', '2020-01-01'),
        end_date=config.get('data.end_date', '2023-01-01')
    )
    
    print(f"   ✓ Loaded {len(data)} observations with {len(data.columns)} variables")
    print(f"   ✓ Variables: {list(data.columns)}")
    print(f"   ✓ Date range: {data.index.min().date()} to {data.index.max().date()}")
    
    print("\n2. Data Preprocessing...")
    processed_data = analyzer.preprocess_data(
        method=config.get('preprocessing.stationarity_method', 'diff'),
        normalize=config.get('preprocessing.normalize', False)
    )
    
    print(f"   ✓ Data made stationary using {config.get('preprocessing.stationarity_method', 'diff')} method")
    print(f"   ✓ Processed data shape: {processed_data.shape}")
    
    print("\n3. Fitting Forecasting Models...")
    forecast_models = config.get('forecasting.models', ['var', 'arima'])
    forecasters = analyzer.fit_forecasters(models=forecast_models)
    
    print(f"   ✓ Successfully fitted {len(forecasters)} forecasting models:")
    for model_name in forecasters.keys():
        print(f"     - {model_name.upper()}")
    
    print("\n4. Generating Forecasts...")
    forecast_steps = config.get('forecasting.steps', 30)
    forecasts = analyzer.generate_forecasts(steps=forecast_steps)
    
    print(f"   ✓ Generated {forecast_steps}-step forecasts from {len(forecasts)} models")
    
    print("\n5. Anomaly Detection...")
    anomaly_methods = config.get('anomaly_detection.methods', ['statistical'])
    detectors = analyzer.fit_anomaly_detectors(methods=anomaly_methods)
    anomalies = analyzer.detect_anomalies()
    
    print(f"   ✓ Detected anomalies using {len(anomaly_methods)} methods:")
    for method_name in anomaly_methods:
        if method_name in anomalies:
            anomaly_data = anomalies[method_name]
            if 'is_anomaly' in anomaly_data.columns:
                n_anomalies = anomaly_data['is_anomaly'].sum()
                percentage = (n_anomalies / len(anomaly_data)) * 100
                print(f"     - {method_name.title()}: {n_anomalies} anomalies ({percentage:.1f}%)")
            else:
                print(f"     - {method_name.title()}: Anomaly detection completed")
    
    print("\n6. Creating Visualizations...")
    analyzer.create_visualizations(save_plots=True)
    print("   ✓ Visualizations created and saved to plots/ directory")
    
    print("\n7. Summary Statistics...")
    summary = analyzer.get_summary_statistics()
    
    print("\n   Data Information:")
    data_info = summary['data_info']
    print(f"     - Observations: {data_info['n_observations']}")
    print(f"     - Variables: {data_info['n_variables']}")
    print(f"     - Date Range: {data_info['date_range'][0].date()} to {data_info['date_range'][1].date()}")
    
    print("\n   Model Performance:")
    for model_name, forecast in forecasts.items():
        print(f"     - {model_name.upper()} Model:")
        for col in forecast.columns:
            mean_forecast = forecast[col].mean()
            print(f"       * {col}: {mean_forecast:.2f}")
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    
    print("\nKey Features Demonstrated:")
    print("✓ Modern Python practices (type hints, docstrings, logging)")
    print("✓ Multiple forecasting models (VAR, ARIMA, Prophet, LSTM)")
    print("✓ Advanced anomaly detection methods")
    print("✓ Comprehensive data preprocessing")
    print("✓ Professional visualizations")
    print("✓ Configuration management")
    print("✓ Error handling and validation")
    
    print("\nNext Steps:")
    print("- Run 'streamlit run app.py' for interactive web interface")
    print("- Check plots/ directory for saved visualizations")
    print("- Modify config.yaml for custom parameters")
    print("- Run 'pytest tests/' for unit tests")
    
    return analyzer


if __name__ == "__main__":
    try:
        analyzer = main()
        
        # Optional: Save results
        print("\nSaving analysis results...")
        results = analyzer.run_complete_analysis(
            forecast_models=['var', 'arima'],
            anomaly_methods=['statistical', 'isolation_forest']
        )
        
        print("✓ Analysis results saved successfully")
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        print(f"\n❌ Analysis failed: {e}")
        print("Please check the logs for detailed error information.")
        sys.exit(1)

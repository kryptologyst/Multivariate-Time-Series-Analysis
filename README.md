# Multivariate Time Series Analysis

A comprehensive toolkit for analyzing multivariate time series data with state-of-the-art forecasting and anomaly detection methods.

## Features

- **Multiple Forecasting Models**: VAR, ARIMA, Prophet, LSTM, and Ensemble methods
- **Advanced Anomaly Detection**: Statistical, Isolation Forest, Autoencoder, and Multivariate approaches
- **Interactive Web Interface**: Streamlit-based dashboard for data exploration and analysis
- **Comprehensive Visualizations**: Time series plots, correlation matrices, forecasts, and anomaly detection results
- **Synthetic Data Generation**: Realistic multivariate time series for testing and demonstration
- **Real Data Support**: Integration with yfinance for stock market data
- **Modern Python Practices**: Type hints, docstrings, logging, and configuration management

## Installation

### Prerequisites

- Python 3.10+
- pip or conda

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Optional Dependencies

For real data support:
```bash
pip install yfinance
```

For advanced forecasting:
```bash
pip install pmdarima prophet
```

For deep learning models:
```bash
pip install tensorflow torch
```

## Quick Start

### Using the Streamlit Interface

1. Launch the web interface:
```bash
streamlit run app.py
```

2. Open your browser and navigate to `http://localhost:8501`

3. Configure your analysis parameters in the sidebar

4. Load data and run analyses through the interactive tabs

### Using the Python API

```python
from src.analysis import MultivariateTimeSeriesAnalyzer

# Initialize analyzer
analyzer = MultivariateTimeSeriesAnalyzer(
    use_real_data=False,  # Use synthetic data
    random_state=42
)

# Run complete analysis
results = analyzer.run_complete_analysis(
    start_date="2020-01-01",
    end_date="2023-01-01",
    forecast_steps=30,
    forecast_models=['var', 'arima', 'prophet'],
    anomaly_methods=['statistical', 'isolation_forest']
)

# Access results
forecasts = results['forecasts']
anomalies = results['anomaly_results']
```

### Using Individual Components

```python
from src.data_utils import TimeSeriesGenerator, DataPreprocessor
from src.forecasting import VARForecaster, ARIMAForecaster
from src.anomaly_detection import StatisticalAnomalyDetector
from src.visualization import TimeSeriesVisualizer

# Generate synthetic data
generator = TimeSeriesGenerator(random_state=42)
data = generator.generate_stock_data()

# Preprocess data
preprocessor = DataPreprocessor()
processed_data = preprocessor.make_stationary(data)

# Fit forecasting models
var_model = VARForecaster().fit(processed_data)
arima_model = ARIMAForecaster().fit(processed_data)

# Generate forecasts
var_forecast = var_model.predict(steps=30)
arima_forecast = arima_model.predict(steps=30)

# Detect anomalies
anomaly_detector = StatisticalAnomalyDetector().fit(processed_data)
anomalies = anomaly_detector.predict(processed_data)

# Visualize results
visualizer = TimeSeriesVisualizer()
visualizer.plot_time_series(data)
visualizer.plot_forecast(data, var_forecast)
visualizer.plot_anomalies(processed_data, anomalies)
```

## Project Structure

```
multivariate_time_series_analysis/
├── src/                          # Source code
│   ├── __init__.py
│   ├── analysis.py               # Main analysis pipeline
│   ├── data_utils.py             # Data generation and preprocessing
│   ├── forecasting.py            # Forecasting models
│   ├── anomaly_detection.py      # Anomaly detection methods
│   └── visualization.py          # Visualization utilities
├── data/                         # Data storage
├── models/                       # Model storage
├── notebooks/                    # Jupyter notebooks
├── tests/                        # Unit tests
├── config/                       # Configuration files
├── app.py                        # Streamlit application
├── requirements.txt              # Python dependencies
├── config.yaml                   # Configuration file
├── .gitignore                    # Git ignore file
└── README.md                     # This file
```

## Configuration

The project uses YAML configuration files for customizable parameters:

```yaml
# config.yaml
data:
  use_real_data: false
  data_source: "GOOG"
  start_date: "2020-01-01"
  end_date: "2023-01-01"

forecasting:
  models: ["var", "arima", "prophet"]
  steps: 30
  var_max_lags: 15
  arima_auto: true

anomaly_detection:
  methods: ["statistical", "isolation_forest"]
  contamination: 0.1
  threshold: 3.0

visualization:
  figsize: [12, 8]
  dpi: 100
  save_plots: false
```

## Available Models

### Forecasting Models

- **VAR (Vector Autoregression)**: Captures cross-variable dependencies
- **ARIMA**: Univariate autoregressive integrated moving average
- **Prophet**: Facebook's forecasting tool with seasonality handling
- **LSTM**: Long Short-Term Memory neural networks
- **Ensemble**: Combines multiple models for improved accuracy

### Anomaly Detection Methods

- **Statistical**: Z-score, modified Z-score, and IQR-based detection
- **Isolation Forest**: Unsupervised anomaly detection using tree ensembles
- **Autoencoder**: Deep learning approach for anomaly detection
- **Multivariate**: Combines multiple detection methods

## Data Sources

### Synthetic Data
- Realistic stock price and volume data
- Configurable trends, seasonality, and correlations
- Anomaly injection for testing detection methods

### Real Data
- Stock market data via yfinance
- Energy consumption data
- Weather data
- Economic indicators

## Examples

### Basic Analysis
```python
# Simple forecasting example
analyzer = MultivariateTimeSeriesAnalyzer()
data = analyzer.load_data()
processed = analyzer.preprocess_data()
analyzer.fit_forecasters(['var', 'arima'])
forecasts = analyzer.generate_forecasts(steps=30)
```

### Anomaly Detection
```python
# Anomaly detection example
analyzer = MultivariateTimeSeriesAnalyzer()
data = analyzer.load_data()
processed = analyzer.preprocess_data()
analyzer.fit_anomaly_detectors(['statistical', 'isolation_forest'])
anomalies = analyzer.detect_anomalies()
```

### Custom Data
```python
# Using your own data
import pandas as pd
from src.analysis import MultivariateTimeSeriesAnalyzer

# Load your data
your_data = pd.read_csv('your_data.csv', index_col=0, parse_dates=True)

# Initialize analyzer
analyzer = MultivariateTimeSeriesAnalyzer()

# Set your data
analyzer.raw_data = your_data
analyzer.processed_data = analyzer.preprocessor.make_stationary(your_data)

# Run analysis
analyzer.fit_forecasters(['var', 'arima'])
forecasts = analyzer.generate_forecasts(steps=30)
```

## Performance Considerations

- **Memory Usage**: Large datasets may require chunking or sampling
- **Training Time**: Deep learning models (LSTM, Autoencoder) require more time
- **Model Selection**: Start with simpler models (VAR, ARIMA) for quick results
- **Parallel Processing**: Some models support parallel fitting

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed
2. **Memory Issues**: Reduce dataset size or use simpler models
3. **Convergence Issues**: Adjust model parameters or try different models
4. **Data Format**: Ensure data has proper datetime index

### Getting Help

- Check the logs for detailed error messages
- Verify data format and preprocessing steps
- Try with synthetic data first to isolate issues
- Consult model-specific documentation

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Built with modern Python libraries (pandas, numpy, scikit-learn, statsmodels)
- Visualization powered by matplotlib, seaborn, and plotly
- Web interface created with Streamlit
- Inspired by academic research in time series analysis

## Citation

If you use this project in your research, please cite:

```bibtex
@software{multivariate_timeseries_analysis,
  title={Multivariate Time Series Analysis Toolkit},
  author={Kryptologyst},
  year={2025},
  url={https://github.com/kryptologyst/Multivariate-Time-Series-Analysis}
}
```
# Multivariate-Time-Series-Analysis

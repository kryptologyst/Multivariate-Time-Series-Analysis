"""
Visualization utilities for multivariate time series analysis.

This module provides comprehensive plotting functions for time series data,
forecasts, anomalies, and analysis results.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class TimeSeriesVisualizer:
    """Comprehensive visualization class for time series analysis."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8), dpi: int = 100):
        """
        Initialize the visualizer.
        
        Args:
            figsize: Default figure size
            dpi: Figure DPI
        """
        self.figsize = figsize
        self.dpi = dpi
        plt.rcParams['figure.dpi'] = dpi
    
    def plot_time_series(
        self,
        data: pd.DataFrame,
        title: str = "Time Series Plot",
        subplots: bool = True,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot multivariate time series data.
        
        Args:
            data: DataFrame with time series data
            title: Plot title
            subplots: Whether to create subplots for each variable
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if subplots and len(data.columns) > 1:
            data.plot(subplots=True, ax=ax, figsize=self.figsize)
            plt.suptitle(title, fontsize=16, y=0.98)
        else:
            data.plot(ax=ax, figsize=self.figsize)
            ax.set_title(title, fontsize=16)
        
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_correlation_matrix(
        self,
        data: pd.DataFrame,
        title: str = "Correlation Matrix",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot correlation matrix heatmap.
        
        Args:
            data: DataFrame with time series data
            title: Plot title
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        corr_matrix = data.corr()
        sns.heatmap(
            corr_matrix,
            annot=True,
            cmap='coolwarm',
            center=0,
            square=True,
            ax=ax
        )
        
        ax.set_title(title, fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_forecast(
        self,
        historical_data: pd.DataFrame,
        forecast_data: pd.DataFrame,
        title: str = "Time Series Forecast",
        confidence_intervals: Optional[pd.DataFrame] = None,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot historical data with forecasts.
        
        Args:
            historical_data: Historical time series data
            forecast_data: Forecast data
            title: Plot title
            confidence_intervals: Confidence intervals for forecasts
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(
            len(historical_data.columns),
            1,
            figsize=(self.figsize[0], self.figsize[1] * len(historical_data.columns) / 2)
        )
        
        if len(historical_data.columns) == 1:
            axes = [axes]
        
        for i, col in enumerate(historical_data.columns):
            ax = axes[i]
            
            # Plot historical data
            ax.plot(historical_data.index, historical_data[col], 
                   label='Historical', color='blue', alpha=0.7)
            
            # Plot forecast
            ax.plot(forecast_data.index, forecast_data[col], 
                   label='Forecast', color='red', linestyle='--')
            
            # Plot confidence intervals if provided
            if confidence_intervals is not None and col in confidence_intervals.columns:
                ax.fill_between(
                    forecast_data.index,
                    confidence_intervals[f'{col}_lower'],
                    confidence_intervals[f'{col}_upper'],
                    alpha=0.3,
                    color='red',
                    label='Confidence Interval'
                )
            
            ax.set_title(f'{col} - {title}', fontsize=14)
            ax.set_xlabel('Date')
            ax.set_ylabel(col)
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_anomalies(
        self,
        data: pd.DataFrame,
        anomalies: pd.DataFrame,
        title: str = "Anomaly Detection Results",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot time series with detected anomalies highlighted.
        
        Args:
            data: Original time series data
            anomalies: Boolean DataFrame indicating anomalies
            title: Plot title
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(
            len(data.columns),
            1,
            figsize=(self.figsize[0], self.figsize[1] * len(data.columns) / 2)
        )
        
        if len(data.columns) == 1:
            axes = [axes]
        
        for i, col in enumerate(data.columns):
            ax = axes[i]
            
            # Plot time series
            ax.plot(data.index, data[col], color='blue', alpha=0.7, label='Normal')
            
            # Highlight anomalies
            if 'is_anomaly' in anomalies.columns:
                anomaly_mask = anomalies['is_anomaly']
            else:
                anomaly_mask = anomalies.iloc[:, 0] if len(anomalies.columns) > 0 else pd.Series(False, index=data.index)
            
            anomaly_data = data[anomaly_mask]
            if len(anomaly_data) > 0:
                ax.scatter(anomaly_data.index, anomaly_data[col], 
                          color='red', s=50, label='Anomaly', zorder=5)
            
            ax.set_title(f'{col} - {title}', fontsize=14)
            ax.set_xlabel('Date')
            ax.set_ylabel(col)
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_anomaly_scores(
        self,
        data: pd.DataFrame,
        scores: pd.DataFrame,
        title: str = "Anomaly Scores",
        threshold: Optional[float] = None,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot anomaly scores over time.
        
        Args:
            data: Original time series data
            scores: Anomaly scores DataFrame
            title: Plot title
            threshold: Threshold line for anomaly detection
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(
            len(data.columns) + 1,
            1,
            figsize=(self.figsize[0], self.figsize[1] * (len(data.columns) + 1) / 2)
        )
        
        # Plot original data
        for i, col in enumerate(data.columns):
            axes[i].plot(data.index, data[col], color='blue', alpha=0.7)
            axes[i].set_title(f'{col} - Original Data', fontsize=12)
            axes[i].set_ylabel(col)
            axes[i].grid(True, alpha=0.3)
        
        # Plot anomaly scores
        ax_scores = axes[-1]
        
        if 'anomaly_score' in scores.columns:
            ax_scores.plot(scores.index, scores['anomaly_score'], color='red', alpha=0.7)
            ax_scores.set_title('Anomaly Scores', fontsize=12)
            ax_scores.set_ylabel('Score')
            
            if threshold is not None:
                ax_scores.axhline(y=threshold, color='orange', linestyle='--', 
                                label=f'Threshold: {threshold:.2f}')
                ax_scores.legend()
        else:
            # Plot all score columns
            for col in scores.columns:
                ax_scores.plot(scores.index, scores[col], alpha=0.7, label=col)
            ax_scores.set_title('Anomaly Scores', fontsize=12)
            ax_scores.set_ylabel('Score')
            ax_scores.legend()
        
        ax_scores.grid(True, alpha=0.3)
        ax_scores.set_xlabel('Date')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_model_comparison(
        self,
        historical_data: pd.DataFrame,
        forecasts: Dict[str, pd.DataFrame],
        title: str = "Model Comparison",
        save_path: Optional[str] = None
    ) -> None:
        """
        Compare forecasts from different models.
        
        Args:
            historical_data: Historical time series data
            forecasts: Dictionary of model forecasts
            title: Plot title
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(
            len(historical_data.columns),
            1,
            figsize=(self.figsize[0], self.figsize[1] * len(historical_data.columns) / 2)
        )
        
        if len(historical_data.columns) == 1:
            axes = [axes]
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(forecasts)))
        
        for i, col in enumerate(historical_data.columns):
            ax = axes[i]
            
            # Plot historical data
            ax.plot(historical_data.index, historical_data[col], 
                   label='Historical', color='black', linewidth=2)
            
            # Plot forecasts
            for j, (model_name, forecast) in enumerate(forecasts.items()):
                if col in forecast.columns:
                    ax.plot(forecast.index, forecast[col], 
                           label=model_name, color=colors[j], linestyle='--')
            
            ax.set_title(f'{col} - {title}', fontsize=14)
            ax.set_xlabel('Date')
            ax.set_ylabel(col)
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_decomposition(
        self,
        data: pd.DataFrame,
        title: str = "Time Series Decomposition",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot seasonal decomposition of time series.
        
        Args:
            data: Time series data
            title: Plot title
            save_path: Path to save the plot
        """
        try:
            from statsmodels.tsa.seasonal import seasonal_decompose
            
            fig, axes = plt.subplots(
                len(data.columns),
                4,
                figsize=(self.figsize[0] * 2, self.figsize[1] * len(data.columns) / 2)
            )
            
            if len(data.columns) == 1:
                axes = axes.reshape(1, -1)
            
            for i, col in enumerate(data.columns):
                series = data[col].dropna()
                
                # Perform decomposition
                decomposition = seasonal_decompose(series, model='additive', period=30)
                
                # Plot components
                axes[i, 0].plot(decomposition.observed)
                axes[i, 0].set_title(f'{col} - Original')
                
                axes[i, 1].plot(decomposition.trend)
                axes[i, 1].set_title(f'{col} - Trend')
                
                axes[i, 2].plot(decomposition.seasonal)
                axes[i, 2].set_title(f'{col} - Seasonal')
                
                axes[i, 3].plot(decomposition.resid)
                axes[i, 3].set_title(f'{col} - Residual')
                
                for j in range(4):
                    axes[i, j].grid(True, alpha=0.3)
            
            plt.suptitle(title, fontsize=16)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            
            plt.show()
            
        except ImportError:
            logger.warning("statsmodels not available for decomposition")
        except Exception as e:
            logger.error(f"Error in decomposition: {e}")
    
    def plot_distribution(
        self,
        data: pd.DataFrame,
        title: str = "Data Distribution",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot distribution of time series data.
        
        Args:
            data: Time series data
            title: Plot title
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(
            2,
            len(data.columns),
            figsize=(self.figsize[0] * len(data.columns) / 2, self.figsize[1])
        )
        
        if len(data.columns) == 1:
            axes = axes.reshape(-1, 1)
        
        for i, col in enumerate(data.columns):
            series = data[col].dropna()
            
            # Histogram
            axes[0, i].hist(series, bins=30, alpha=0.7, edgecolor='black')
            axes[0, i].set_title(f'{col} - Histogram')
            axes[0, i].set_xlabel(col)
            axes[0, i].set_ylabel('Frequency')
            axes[0, i].grid(True, alpha=0.3)
            
            # Box plot
            axes[1, i].boxplot(series)
            axes[1, i].set_title(f'{col} - Box Plot')
            axes[1, i].set_ylabel(col)
            axes[1, i].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def create_dashboard(
        self,
        data: pd.DataFrame,
        forecasts: Optional[Dict[str, pd.DataFrame]] = None,
        anomalies: Optional[pd.DataFrame] = None,
        title: str = "Time Series Analysis Dashboard",
        save_path: Optional[str] = None
    ) -> None:
        """
        Create a comprehensive dashboard with multiple plots.
        
        Args:
            data: Time series data
            forecasts: Dictionary of forecasts
            anomalies: Anomaly detection results
            title: Dashboard title
            save_path: Path to save the dashboard
        """
        n_plots = 2  # Basic plots
        if forecasts:
            n_plots += 1
        if anomalies is not None:
            n_plots += 1
        
        fig, axes = plt.subplots(
            n_plots,
            1,
            figsize=(self.figsize[0], self.figsize[1] * n_plots / 2)
        )
        
        if n_plots == 1:
            axes = [axes]
        
        plot_idx = 0
        
        # Time series plot
        if len(data.columns) > 1:
            for col in data.columns:
                axes[plot_idx].plot(data.index, data[col], label=col, alpha=0.7)
            axes[plot_idx].legend()
        else:
            axes[plot_idx].plot(data.index, data.iloc[:, 0], alpha=0.7)
        
        axes[plot_idx].set_title('Time Series Data')
        axes[plot_idx].grid(True, alpha=0.3)
        plot_idx += 1
        
        # Correlation matrix
        if len(data.columns) > 1:
            corr_matrix = data.corr()
            im = axes[plot_idx].imshow(corr_matrix, cmap='coolwarm', aspect='auto')
            axes[plot_idx].set_title('Correlation Matrix')
            axes[plot_idx].set_xticks(range(len(data.columns)))
            axes[plot_idx].set_yticks(range(len(data.columns)))
            axes[plot_idx].set_xticklabels(data.columns, rotation=45)
            axes[plot_idx].set_yticklabels(data.columns)
            
            # Add correlation values
            for i in range(len(data.columns)):
                for j in range(len(data.columns)):
                    axes[plot_idx].text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                                      ha='center', va='center', color='black')
            
            plt.colorbar(im, ax=axes[plot_idx])
            plot_idx += 1
        
        # Forecasts
        if forecasts and plot_idx < n_plots:
            for model_name, forecast in forecasts.items():
                for col in forecast.columns:
                    if col in data.columns:
                        axes[plot_idx].plot(forecast.index, forecast[col], 
                                          label=f'{model_name} - {col}', linestyle='--')
            
            axes[plot_idx].set_title('Forecasts')
            axes[plot_idx].legend()
            axes[plot_idx].grid(True, alpha=0.3)
            plot_idx += 1
        
        # Anomalies
        if anomalies is not None and plot_idx < n_plots:
            for col in data.columns:
                axes[plot_idx].plot(data.index, data[col], alpha=0.7, label=col)
                
                if 'is_anomaly' in anomalies.columns:
                    anomaly_mask = anomalies['is_anomaly']
                    anomaly_data = data[anomaly_mask]
                    if len(anomaly_data) > 0:
                        axes[plot_idx].scatter(anomaly_data.index, anomaly_data[col], 
                                             color='red', s=30, label='Anomaly')
            
            axes[plot_idx].set_title('Anomaly Detection')
            axes[plot_idx].legend()
            axes[plot_idx].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()

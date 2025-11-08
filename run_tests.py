#!/usr/bin/env python3
"""
Test runner for multivariate time series analysis package.

This script runs the unit tests and provides a summary of the test results.
"""

import sys
import os
import subprocess
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_tests():
    """Run the unit tests."""
    logger.info("Starting test suite...")
    
    try:
        # Run pytest
        result = subprocess.run([
            sys.executable, '-m', 'pytest', 
            'tests/', 
            '-v', 
            '--tb=short',
            '--cov=src',
            '--cov-report=term-missing'
        ], capture_output=True, text=True)
        
        # Print output
        print("STDOUT:")
        print(result.stdout)
        
        if result.stderr:
            print("STDERR:")
            print(result.stderr)
        
        # Return code
        if result.returncode == 0:
            logger.info("All tests passed!")
            return True
        else:
            logger.error(f"Tests failed with return code {result.returncode}")
            return False
            
    except Exception as e:
        logger.error(f"Error running tests: {e}")
        return False


def run_basic_functionality_test():
    """Run a basic functionality test."""
    logger.info("Running basic functionality test...")
    
    try:
        # Add src to path
        sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
        
        from src.analysis import MultivariateTimeSeriesAnalyzer
        
        # Initialize analyzer
        analyzer = MultivariateTimeSeriesAnalyzer(random_state=42)
        
        # Load data
        data = analyzer.load_data(n_observations=50)
        logger.info(f"✓ Data loaded: {data.shape}")
        
        # Preprocess data
        processed_data = analyzer.preprocess_data()
        logger.info(f"✓ Data preprocessed: {processed_data.shape}")
        
        # Fit forecasters
        forecasters = analyzer.fit_forecasters(models=['var'])
        logger.info(f"✓ Forecasters fitted: {len(forecasters)}")
        
        # Generate forecasts
        forecasts = analyzer.generate_forecasts(steps=5)
        logger.info(f"✓ Forecasts generated: {len(forecasts)}")
        
        # Fit anomaly detectors
        detectors = analyzer.fit_anomaly_detectors(methods=['statistical'])
        logger.info(f"✓ Anomaly detectors fitted: {len(detectors)}")
        
        # Detect anomalies
        anomalies = analyzer.detect_anomalies()
        logger.info(f"✓ Anomalies detected: {len(anomalies)}")
        
        logger.info("✓ Basic functionality test passed!")
        return True
        
    except Exception as e:
        logger.error(f"Basic functionality test failed: {e}")
        return False


def main():
    """Main test runner function."""
    print("=" * 60)
    print("MULTIVARIATE TIME SERIES ANALYSIS - TEST SUITE")
    print("=" * 60)
    
    # Check if pytest is available
    try:
        import pytest
        logger.info("pytest is available")
    except ImportError:
        logger.warning("pytest not available, running basic functionality test only")
        success = run_basic_functionality_test()
    else:
        # Run full test suite
        success = run_tests()
        
        if success:
            # Also run basic functionality test
            logger.info("Running additional basic functionality test...")
            basic_success = run_basic_functionality_test()
            success = success and basic_success
    
    print("\n" + "=" * 60)
    if success:
        print("✓ ALL TESTS PASSED")
        print("The multivariate time series analysis package is working correctly!")
    else:
        print("❌ SOME TESTS FAILED")
        print("Please check the error messages above for details.")
    print("=" * 60)
    
    return success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

"""
Main entry point - Run all ML practice sections
"""
import sys
import os
from pathlib import Path

# Ensure output directory exists
Path("output").mkdir(exist_ok=True)

# Import sections
from src.section_01_polynomial_regression import run_polynomial_regression
from src.section_02_neural_networks import run_neural_networks
from src.utils import setup_logging

logger = setup_logging()

def print_header():
    """Print project header"""
    print("\n" + "="*70)
    print(" "*15 + "ML PRACTICES - LOCAL PROJECT")
    print("="*70)
    print("\nThis project demonstrates key ML concepts:")
    print("  1. Polynomial Regression - Bias/Variance Tradeoff")
    print("  2. Regularization - Controlling Model Complexity")
    print("  3. Neural Networks - Classification with Different Architectures")
    print("  4. Cross-Validation - Hyperparameter Tuning")
    print("\n" + "="*70 + "\n")

def print_footer():
    """Print completion message"""
    print("\n" + "="*70)
    print("✓ ALL SECTIONS COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nOutput files generated:")
    print("  - output/01_polynomial_regression.png")
    print("  - output/02_regularization_tuning.png")
    print("  - output/03_model_comparison.png")
    print("  - output/04_nn_regularization_tuning.png")
    print("  - output/01_polynomial_metrics.json")
    print("  - output/02_neural_network_metrics.json")
    print("  - output/execution.log")
    print("\nMetrics and plots have been saved to the 'output' directory.\n")

def main():
    """Main execution function"""
    try:
        print_header()
        
        # Section 1: Polynomial Regression
        if run_polynomial_regression():
            logger.info("✓ Polynomial Regression section passed")
        
        # Section 2: Neural Networks
        if run_neural_networks():
            logger.info("✓ Neural Networks section passed")
        
        print_footer()
        logger.info("PROJECT COMPLETED SUCCESSFULLY")
        
        return 0
    
    except Exception as e:
        logger.error(f"Error during execution: {str(e)}", exc_info=True)
        print(f"\n✗ ERROR: {str(e)}")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

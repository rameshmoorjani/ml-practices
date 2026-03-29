"""
Run individual sections of the ML project
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.section_01_polynomial_regression import run_polynomial_regression
from src.section_02_neural_networks import run_neural_networks

def main():
    """Run individual sections based on command line argument"""
    if len(sys.argv) < 2:
        print("Usage: python run_section.py <section_number>")
        print("\nAvailable sections:")
        print("  1 - Polynomial Regression & Regularization")
        print("  2 - Neural Networks & Classification")
        print("\nExample: python run_section.py 1")
        return 1
    
    section = sys.argv[1]
    
    try:
        if section == "1":
            run_polynomial_regression()
        elif section == "2":
            run_neural_networks()
        else:
            print(f"Unknown section: {section}")
            return 1
        
        return 0
    
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

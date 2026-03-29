"""
Section 1: Polynomial Regression - Training vs Test Error
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures
from pathlib import Path
import json
from src.utils import eval_mse, setup_logging, save_metrics

logger = setup_logging()

def generate_polynomial_data(n_samples=40, seed=42):
    """Generate polynomial regression dataset"""
    np.random.seed(seed)
    X = np.random.rand(n_samples, 1) * 5
    y = 2*X**2 + X + np.random.randn(n_samples, 1) * 5
    return X, y

def split_data(X, y, seed=1):
    """Split data into train/cv/test sets (60% train, 20% cv, 20% test)"""
    # First split: separate training set (60%) from rest (40% = 20% cv + 20% test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=seed
    )
    # Second split: split remaining 40% into CV (50% = 20%) and Test (50% = 20%)
    X_cv, X_test, y_cv, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=seed
    )
    return X_train, X_cv, X_test, y_train, y_cv, y_test

def train_polynomial_models(X_train, X_cv, X_test, y_train, y_cv, y_test, max_degree=8):
    """Train polynomial models with varying degrees"""
    logger.info("=== Starting Polynomial Regression Analysis ===")
    
    err_train = np.zeros(max_degree)
    err_cv = np.zeros(max_degree)
    err_test = np.zeros(max_degree)
    
    logger.info(f"Training models with degrees 1 to {max_degree}...")
    print(f"\n{'Degree':<10} {'Train MSE':<15} {'CV MSE':<15} {'Test MSE':<15}")
    print("-" * 55)
    
    for degree in range(1, max_degree + 1):
        # Create polynomial features
        poly = PolynomialFeatures(degree)
        X_train_poly = poly.fit_transform(X_train)
        X_cv_poly = poly.transform(X_cv)
        X_test_poly = poly.transform(X_test)
        
        # Train model
        model = LinearRegression()
        model.fit(X_train_poly, y_train)
        
        # Evaluate
        y_train_pred = model.predict(X_train_poly)
        y_cv_pred = model.predict(X_cv_poly)
        y_test_pred = model.predict(X_test_poly)
        
        err_train[degree - 1] = eval_mse(y_train.flatten(), y_train_pred.flatten())
        err_cv[degree - 1] = eval_mse(y_cv.flatten(), y_cv_pred.flatten())
        err_test[degree - 1] = eval_mse(y_test.flatten(), y_test_pred.flatten())
        
        print(f"{degree:<10} {err_train[degree-1]:<15.4f} {err_cv[degree-1]:<15.4f} {err_test[degree-1]:<15.4f}")
    
    optimal_degree = np.argmin(err_cv) + 1
    logger.info(f"Optimal polynomial degree: {optimal_degree}")
    
    return err_train, err_cv, err_test, optimal_degree

def tune_regularization(X_train, X_cv, y_train, y_cv, degree=6):
    """Tune regularization parameter lambda"""
    logger.info("=== Starting Regularization Tuning ===")
    
    lambda_range = np.array([0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
    err_train_reg = np.zeros(len(lambda_range))
    err_cv_reg = np.zeros(len(lambda_range))
    
    logger.info(f"Testing {len(lambda_range)} regularization values with degree {degree}...")
    print(f"\n{'Lambda':<15} {'Train MSE':<15} {'CV MSE':<15}")
    print("-" * 45)
    
    for i, lambda_val in enumerate(lambda_range):
        # Create polynomial features
        poly = PolynomialFeatures(degree)
        X_train_poly = poly.fit_transform(X_train)
        X_cv_poly = poly.transform(X_cv)
        
        # Train Ridge regression
        model = Ridge(alpha=lambda_val)
        model.fit(X_train_poly, y_train)
        
        # Evaluate
        y_train_pred = model.predict(X_train_poly)
        y_cv_pred = model.predict(X_cv_poly)
        
        err_train_reg[i] = eval_mse(y_train.flatten(), y_train_pred.flatten())
        err_cv_reg[i] = eval_mse(y_cv.flatten(), y_cv_pred.flatten())
        
        print(f"{lambda_val:<15} {err_train_reg[i]:<15.4f} {err_cv_reg[i]:<15.4f}")
    
    optimal_lambda_idx = np.argmin(err_cv_reg)
    optimal_lambda = lambda_range[optimal_lambda_idx]
    logger.info(f"Optimal lambda: {optimal_lambda}")
    
    return lambda_range, err_train_reg, err_cv_reg, optimal_lambda

def plot_polynomial_results(err_train, err_cv, err_test, optimal_degree):
    """Plot polynomial regression results"""
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Training vs CV Error
    plt.subplot(1, 2, 1)
    degrees = range(1, len(err_train) + 1)
    plt.plot(degrees, err_train, 'b-o', label='Training Error', linewidth=2)
    plt.plot(degrees, err_cv, 'r-s', label='CV Error', linewidth=2)
    plt.axvline(optimal_degree, color='green', linestyle='--', label=f'Optimal Degree = {optimal_degree}')
    plt.xlabel('Polynomial Degree', fontsize=11)
    plt.ylabel('MSE', fontsize=11)
    plt.title('Training vs CV Error', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: All three error curves
    plt.subplot(1, 2, 2)
    plt.plot(degrees, err_train, 'b-o', label='Training', linewidth=2)
    plt.plot(degrees, err_cv, 'r-s', label='CV', linewidth=2)
    plt.plot(degrees, err_test, 'g-^', label='Test', linewidth=2)
    plt.axvline(optimal_degree, color='orange', linestyle='--', linewidth=2)
    plt.xlabel('Polynomial Degree', fontsize=11)
    plt.ylabel('MSE', fontsize=11)
    plt.title('Train/CV/Test Error Comparison', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('output/01_polynomial_regression.png', dpi=100, bbox_inches='tight')
    logger.info("Saved plot: output/01_polynomial_regression.png")
    plt.close()

def plot_regularization_results(lambda_range, err_train_reg, err_cv_reg, optimal_lambda):
    """Plot regularization tuning results"""
    plt.figure(figsize=(10, 5))
    
    plt.plot(lambda_range, err_train_reg, 'b-o', label='Training Error', linewidth=2, markersize=6)
    plt.plot(lambda_range, err_cv_reg, 'r-s', label='CV Error', linewidth=2, markersize=6)
    if optimal_lambda > 0:
        plt.axvline(optimal_lambda, color='green', linestyle='--', linewidth=2, label=f'Optimal λ = {optimal_lambda}')
    plt.xscale('log')
    plt.xlabel('Lambda (Regularization)', fontsize=11)
    plt.ylabel('MSE', fontsize=11)
    plt.title('Training vs CV Error by Regularization Parameter', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    plt.savefig('output/02_regularization_tuning.png', dpi=100, bbox_inches='tight')
    logger.info("Saved plot: output/02_regularization_tuning.png")
    plt.close()

def run_polynomial_regression():
    """Execute polynomial regression section"""
    print("\n" + "="*60)
    print("SECTION 1: POLYNOMIAL REGRESSION")
    print("="*60)
    
    # Generate and split data
    X, y = generate_polynomial_data(n_samples=40, seed=42)
    X_train, X_cv, X_test, y_train, y_cv, y_test = split_data(X, y, seed=42)
    
    logger.info(f"Dataset shapes - Train: {X_train.shape}, CV: {X_cv.shape}, Test: {X_test.shape}")
    
    # Train models with varying degrees
    err_train, err_cv, err_test, optimal_degree = train_polynomial_models(
        X_train, X_cv, X_test, y_train, y_cv, y_test, max_degree=8
    )
    
    # Tune regularization
    lambda_range, err_train_reg, err_cv_reg, optimal_lambda = tune_regularization(
        X_train, X_cv, y_train, y_cv, degree=6
    )
    
    # Plot results
    plot_polynomial_results(err_train, err_cv, err_test, optimal_degree)
    plot_regularization_results(lambda_range, err_train_reg, err_cv_reg, optimal_lambda)
    
    # Save metrics
    metrics = {
        "optimal_degree": int(optimal_degree),
        "optimal_lambda": float(optimal_lambda),
        "min_cv_error": float(np.min(err_cv)),
        "train_test_gap": float(err_test[optimal_degree-1] - err_train[optimal_degree-1])
    }
    save_metrics(metrics, "01_polynomial_metrics.json", "Polynomial Regression")
    
    logger.info("Polynomial Regression section completed!\n")
    
    return True

if __name__ == "__main__":
    run_polynomial_regression()

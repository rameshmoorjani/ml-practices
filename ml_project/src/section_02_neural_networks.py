"""
Section 2: Neural Networks - Classification
"""
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.optimizers import Adam
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from src.utils import eval_cat_err, setup_logging, save_metrics, flatten_arrays

logger = setup_logging()

def generate_classification_data(n_samples=300, n_classes=6, seed=100):
    """Generate multi-class classification dataset"""
    np.random.seed(seed)
    centers = [[0, 0], [2, 2], [-2, 2], [0, 4], [2, 0], [-2, 0]]
    X, y = make_blobs(n_samples=n_samples, centers=centers[:n_classes], 
                      n_features=2, random_state=seed)
    return X, y, n_classes

def split_classification_data(X, y, seed=1):
    """Split classification data into train/cv/test"""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.50, random_state=seed
    )
    X_cv, X_test, y_cv, y_test = train_test_split(
        X_temp, y_temp, test_size=0.20, random_state=seed
    )
    return X_train, X_cv, X_test, y_train, y_cv, y_test

def get_predictions(model, X):
    """Get class predictions from model"""
    logits = model.predict(X, verbose=0)
    return np.argmax(logits, axis=1)

def build_complex_model(input_dim, num_classes, seed=1234):
    """Build complex 3-layer neural network"""
    tf.random.set_seed(seed)
    model = Sequential([
        Dense(120, activation='relu', name='L1', input_shape=(input_dim,)),
        Dense(40, activation='relu', name='L2'),
        Dense(num_classes, activation='linear', name='L3')
    ], name='ComplexModel')
    
    model.compile(
        loss=SparseCategoricalCrossentropy(from_logits=True),
        optimizer=Adam(learning_rate=0.01)
    )
    return model

def build_simple_model(input_dim, num_classes, seed=1234):
    """Build simple 2-layer neural network"""
    tf.random.set_seed(seed)
    model = Sequential([
        Dense(6, activation='relu', name='L1', input_shape=(input_dim,)),
        Dense(num_classes, activation='linear', name='L2')
    ], name='SimpleModel')
    
    model.compile(
        loss=SparseCategoricalCrossentropy(from_logits=True),
        optimizer=Adam(learning_rate=0.01)
    )
    return model

def build_regularized_model(input_dim, num_classes, lambda_val=0.1, seed=1234):
    """Build complex model with L2 regularization"""
    tf.random.set_seed(seed)
    model = Sequential([
        Dense(120, activation='relu', 
              kernel_regularizer=tf.keras.regularizers.l2(lambda_val),
              name='L1', input_shape=(input_dim,)),
        Dense(40, activation='relu',
              kernel_regularizer=tf.keras.regularizers.l2(lambda_val),
              name='L2'),
        Dense(num_classes, activation='linear', name='L3')
    ], name=f'RegularizedModel_L2_{lambda_val}')
    
    model.compile(
        loss=SparseCategoricalCrossentropy(from_logits=True),
        optimizer=Adam(learning_rate=0.01)
    )
    return model

def train_model(model, X_train, y_train, epochs=300, batch_size=32):
    """Train a model"""
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0
    )
    return history

def evaluate_models(models_dict, X_train, X_cv, X_test, y_train, y_cv, y_test):
    """Evaluate all models"""
    logger.info("=== Model Evaluation ===")
    print(f"\n{'Model':<25} {'Train Error':<15} {'CV Error':<15} {'Test Error':<15}")
    print("-" * 70)
    
    results = {}
    for model_name, model in models_dict.items():
        y_train_pred = get_predictions(model, X_train)
        y_cv_pred = get_predictions(model, X_cv)
        y_test_pred = get_predictions(model, X_test)
        
        train_err = eval_cat_err(y_train, y_train_pred)
        cv_err = eval_cat_err(y_cv, y_cv_pred)
        test_err = eval_cat_err(y_test, y_test_pred)
        
        results[model_name] = {
            'train_error': float(train_err),
            'cv_error': float(cv_err),
            'test_error': float(test_err),
            'overfitting_gap': float(cv_err - train_err)
        }
        
        print(f"{model_name:<25} {train_err:<15.4f} {cv_err:<15.4f} {test_err:<15.4f}")
    
    return results

def tune_regularization_nn(X_train, X_cv, y_train, y_cv, input_dim, num_classes):
    """Tune regularization parameter for neural networks"""
    logger.info("=== Neural Network Regularization Tuning ===")
    
    lambdas = [0.0, 0.001, 0.01, 0.05, 0.1, 0.2]
    train_errors = []
    cv_errors = []
    
    print(f"\n{'Lambda':<10} {'Train Error':<15} {'CV Error':<15}")
    print("-" * 40)
    
    for lam in lambdas:
        model = build_regularized_model(input_dim, num_classes, lambda_val=lam)
        train_model(model, X_train, y_train)
        
        y_train_pred = get_predictions(model, X_train)
        y_cv_pred = get_predictions(model, X_cv)
        
        train_err = eval_cat_err(y_train, y_train_pred)
        cv_err = eval_cat_err(y_cv, y_cv_pred)
        
        train_errors.append(train_err)
        cv_errors.append(cv_err)
        
        print(f"{lam:<10} {train_err:<15.4f} {cv_err:<15.4f}")
    
    optimal_lambda_idx = np.argmin(cv_errors)
    optimal_lambda = lambdas[optimal_lambda_idx]
    
    logger.info(f"Optimal lambda: {optimal_lambda}")
    
    return lambdas, train_errors, cv_errors, optimal_lambda

def plot_model_comparison(results):
    """Plot model comparison"""
    models = list(results.keys())
    train_errors = [results[m]['train_error'] for m in models]
    cv_errors = [results[m]['cv_error'] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    plt.figure(figsize=(10, 5))
    plt.bar(x - width/2, train_errors, width, label='Training Error', alpha=0.8)
    plt.bar(x + width/2, cv_errors, width, label='CV Error', alpha=0.8)
    
    plt.xlabel('Model', fontsize=11)
    plt.ylabel('Classification Error', fontsize=11)
    plt.title('Model Comparison: Training vs CV Error', fontsize=12)
    plt.xticks(x, models, rotation=15, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    plt.savefig('output/03_model_comparison.png', dpi=100, bbox_inches='tight')
    logger.info("Saved plot: output/03_model_comparison.png")
    plt.close()

def plot_regularization_nn(lambdas, train_errors, cv_errors, optimal_lambda):
    """Plot neural network regularization tuning"""
    plt.figure(figsize=(10, 5))
    
    plt.plot(lambdas, train_errors, 'b-o', label='Training Error', linewidth=2, markersize=8)
    plt.plot(lambdas, cv_errors, 'r-s', label='CV Error', linewidth=2, markersize=8)
    plt.axvline(optimal_lambda, color='green', linestyle='--', linewidth=2, 
                label=f'Optimal λ = {optimal_lambda}')
    
    plt.xlabel('Regularization Parameter (λ)', fontsize=11)
    plt.ylabel('Classification Error', fontsize=11)
    plt.title('NN Training vs CV Error by Regularization', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig('output/04_nn_regularization_tuning.png', dpi=100, bbox_inches='tight')
    logger.info("Saved plot: output/04_nn_regularization_tuning.png")
    plt.close()

def run_neural_networks():
    """Execute neural network section"""
    print("\n" + "="*60)
    print("SECTION 2: NEURAL NETWORKS - CLASSIFICATION")
    print("="*60)
    
    # Generate and split data
    X, y, num_classes = generate_classification_data(n_samples=300, n_classes=6, seed=100)
    X_train, X_cv, X_test, y_train, y_cv, y_test = split_classification_data(X, y)
    
    logger.info(f"Classification dataset: {X.shape}, Classes: {num_classes}")
    logger.info(f"Train: {X_train.shape}, CV: {X_cv.shape}, Test: {X_test.shape}")
    
    # Build and train models
    logger.info("Building and training models...")
    
    print("\nTraining Complex Model...")
    model_complex = build_complex_model(X_train.shape[1], num_classes)
    train_model(model_complex, X_train, y_train)
    
    print("Training Simple Model...")
    model_simple = build_simple_model(X_train.shape[1], num_classes)
    train_model(model_simple, X_train, y_train)
    
    print("Training Regularized Model...")
    model_regularized = build_regularized_model(X_train.shape[1], num_classes, lambda_val=0.1)
    train_model(model_regularized, X_train, y_train)
    
    # Evaluate models
    models_dict = {
        'Complex': model_complex,
        'Simple': model_simple,
        'Regularized (λ=0.1)': model_regularized
    }
    
    results = evaluate_models(models_dict, X_train, X_cv, X_test, y_train, y_cv, y_test)
    
    # Tune regularization
    lambdas, train_errors, cv_errors, optimal_lambda = tune_regularization_nn(
        X_train, X_cv, y_train, y_cv, X_train.shape[1], num_classes
    )
    
    # Plot results
    plot_model_comparison(results)
    plot_regularization_nn(lambdas, train_errors, cv_errors, optimal_lambda)
    
    # Save metrics
    metrics = {
        'model_comparison': results,
        'regularization_tuning': {
            'lambdas': lambdas,
            'train_errors': train_errors,
            'cv_errors': cv_errors,
            'optimal_lambda': float(optimal_lambda)
        }
    }
    save_metrics(metrics, "02_neural_network_metrics.json", "Neural Networks")
    
    logger.info("Neural Network section completed!\n")
    
    return True

if __name__ == "__main__":
    run_neural_networks()

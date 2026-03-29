# ML Practices

A comprehensive machine learning project demonstrating key concepts in model evaluation, regularization, and hyperparameter tuning. Inspired by Andrew Ng's Machine Learning Specialization, implemented with Python and custom datasets.

## Acknowledgments

Concepts, methodologies, and problem frameworks inspired by [Andrew Ng's Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) on Coursera. This is an independent implementation with original datasets and VS Code workflow (not Jupyter notebooks).

## Project Structure

```
ml_project/
├── config/
│   └── config.yaml           # Configuration parameters
├── src/
│   ├── __init__.py
│   ├── utils.py              # Utility functions (eval_mse, eval_cat_err, logging)
│   ├── section_01_polynomial_regression.py
│   └── section_02_neural_networks.py
├── output/                   # Generated plots and metrics
├── main.py                   # Run all sections sequentially
├── run_section.py           # Run individual sections
└── README.md                # This file
```

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

1. **Navigate to the project directory:**
```bash
cd c:\Users\rames\projects\ml-practices\ml_project
```

2. **Create and activate virtual environment:** (Optional but recommended)
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

3. **Install dependencies:**
```bash
pip install numpy pandas matplotlib scikit-learn tensorflow
pip install pyyaml
```

## Running the Project

### Run All Sections
Execute the complete project (polynomial regression + neural networks):
```bash
python main.py
```

### Run Individual Sections

**Section 1 - Polynomial Regression:**
```bash
python run_section.py 1
```

**Section 2 - Neural Networks:**
```bash
python run_section.py 2
```

## Project Sections

### Section 1: Polynomial Regression & Regularization
- Generates polynomial regression dataset
- Trains models with varying polynomial degrees (1-8)
- Splits data into training (60%), cross-validation (20%), and test (20%) sets
- Evaluates on each split to identify overfitting/underfitting
- Tunes regularization parameter (λ) to optimize model performance

**Outputs:**
- `output/01_polynomial_regression.png` - Polynomial degree vs error curves
- `output/02_regularization_tuning.png` - Regularization parameter vs error
- `output/01_polynomial_metrics.json` - Key metrics and optimal hyperparameters

### Section 2: Neural Networks & Classification
- Generates 6-class classification dataset with 300 samples
- Trains three model architectures:
  - **Complex**: 120 → 40 → 6 units (likely to overfit)
  - **Simple**: 6 → 6 units (may underfit)
  - **Regularized**: 120 → 40 → 6 units with L2 regularization (balanced)
- Compares training, CV, and test performance
- Systematically tunes L2 regularization parameter (λ)

**Outputs:**
- `output/03_model_comparison.png` - Model performance comparison
- `output/04_nn_regularization_tuning.png` - NN regularization tuning
- `output/02_neural_network_metrics.json` - Classification metrics

## Output Files

All results are saved to the `output/` directory:

### Plots (PNG images)
- `01_polynomial_regression.png` - Polynomial regression analysis
- `02_regularization_tuning.png` - Linear model regularization
- `03_model_comparison.png` - Neural network model comparison
- `04_nn_regularization_tuning.png` - Neural network regularization

### Metrics (JSON files)
- `01_polynomial_metrics.json` - Optimal degree, lambda, and errors
- `02_neural_network_metrics.json` - Model performance metrics
- `execution.log` - Full execution log with timestamps

## Key Concepts

### 1. **Bias-Variance Tradeoff**
- **High Bias**: Model is too simple (underfitting)
- **High Variance**: Model is too complex (overfitting)
- Solution: Balance with regularization and proper model complexity

### 2. **Cross-Validation Sets**
- **Training set**: Fit model parameters
- **CV set**: Tune hyperparameters (degree, λ, architecture)
- **Test set**: Evaluate final model performance

### 3. **Error Metrics**
- **Mean Squared Error (MSE)**: Regression evaluation
- **Classification Error**: Fraction of incorrect predictions

### 4. **Regularization (L2)**
- Penalizes large weights: `loss + λ × (sum of squared weights)`
- Controls model complexity
- Reduces overfitting by preventing extreme parameter values

### 5. **Hyperparameter Tuning**
- Test multiple values systematically
- Use CV error to select optimal value
- Visualize performance across range

## Configuration

Edit `config/config.yaml` to customize:
- Model architectures
- Training parameters (epochs, batch size, learning rate)
- Dataset size and random seeds
- Output settings

## Common Issues

### Import Errors
If you get import errors, verify packages are installed:
```bash
pip install -r requirements.txt
```

### Matplotlib Display Issues
If plots don't save, check that `output/` directory exists:
```bash
mkdir output
```

### TensorFlow Warnings
TensorFlow warnings are suppressed in the code. They're normal and can be ignored.

## Next Steps

After completing this project:
1. Modify hyperparameters in `config/config.yaml`
2. Experiment with different model architectures
3. Try different regularization techniques (L1, Dropout, Early Stopping)
4. Add new classification tasks or datasets
5. Implement cross-validation with sklearn's tools

## Resources

- [Scikit-Learn Documentation](https://scikit-learn.org/)
- [TensorFlow/Keras Guide](https://www.tensorflow.org/guide)
- [ML Best Practices](https://developers.google.com/machine-learning/crash-course)

## License

Educational project for learning ML concepts.

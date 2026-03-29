"""
Utility functions for ML Project
"""
import numpy as np
import logging
from pathlib import Path
import json
from datetime import datetime

def setup_logging(log_file="output/execution.log"):
    """Setup logging configuration"""
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def eval_mse(y, yhat):
    """
    Calculate the mean squared error on a data set.
    Args:
      y    : (ndarray  Shape (m,) or (m,1))  target value of each example
      yhat : (ndarray  Shape (m,) or (m,1))  predicted value of each example
    Returns:
      err: (scalar)             
    """
    m = len(y)
    err = 0.0
    for i in range(m):
        err += (y[i] - yhat[i])**2
    err = err / (2*m)
    return err

def eval_cat_err(y, yhat):
    """
    Calculate the classification error (fraction of incorrect predictions)
    Args:
      y    : (ndarray  Shape (m,) or (m,1))  target value of each example
      yhat : (ndarray  Shape (m,) or (m,1))  predicted value of each example
    Returns:
      cerr: (scalar) classification error             
    """
    m = len(y)
    incorrect = 0
    for i in range(m):
        if yhat[i] != y[i]:
            incorrect += 1
    cerr = incorrect / m
    return cerr

def save_metrics(metrics, filename, section_name):
    """Save metrics to JSON file"""
    Path("output").mkdir(exist_ok=True)
    filepath = Path("output") / filename
    
    output_data = {
        "section": section_name,
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics
    }
    
    with open(filepath, 'w') as f:
        json.dump(output_data, f, indent=2, default=str)
    
    return filepath

def flatten_arrays(obj):
    """Convert numpy arrays to lists for JSON serialization"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: flatten_arrays(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [flatten_arrays(item) for item in obj]
    else:
        return obj

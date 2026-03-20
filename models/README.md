# models/

This directory stores saved model artifacts (e.g., `.pkl` or `.joblib` files).

To save a trained model after running the notebook:

```python
import joblib
joblib.dump(best_model, 'models/logistic_regression_best.pkl')
```

These files are excluded from version control by `.gitignore` (binary artifacts belong in a model registry for production systems).

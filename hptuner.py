"""
Hyperparameter optimization library using multidimensional binary search for regression.

Provides optimized hyperparameter tuning for various machine learning regressors
including Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting,
XGBoost, k-NN, and Support Vector Regression.
"""

import numpy as np
import warnings
import time

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR, LinearSVR
from xgboost import XGBRegressor

from typing import Tuple, Dict, Any, List, Callable
from itertools import product

# Suppress sklearn warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn')


def _get_grid_points(ranges: Dict, int_params: set, num_points: int = 3) -> List[Dict]:
    """
    Generate a grid of parameter combinations to test.
    For each parameter, tests num_points evenly spaced values.
    """
    param_values = {}

    for param, (low, high) in ranges.items():
        if param in int_params:
            # For integers, create evenly spaced points
            if high - low + 1 < num_points:
                param_values[param] = list(range(int(low), int(high) + 1))
            else:
                step = (high - low) / (num_points - 1)
                param_values[param] = [int(low + i * step) for i in range(num_points)]
        else:
            # For floats, create evenly spaced points
            param_values[param] = [low + (high - low) * i / (num_points - 1)
                                   for i in range(num_points)]

    # Generate all combinations
    param_names = list(param_values.keys())
    combinations = product(*[param_values[p] for p in param_names])

    grid_points = []
    for combo in combinations:
        grid_points.append(dict(zip(param_names, combo)))

    return grid_points


def _refine_search_space(ranges: Dict, best_params: Dict, int_params: set,
                         shrink_factor: float = 0.5) -> Dict:
    """
    Refine the search space around the best parameters found.
    """
    new_ranges = {}

    for param, (low, high) in ranges.items():
        best_val = best_params[param]
        current_range = high - low
        new_range = current_range * shrink_factor

        new_low = max(low, best_val - new_range / 2)
        new_high = min(high, best_val + new_range / 2)

        # Ensure we have a valid range
        if param in int_params:
            new_low = int(np.floor(new_low))
            new_high = int(np.ceil(new_high))
            if new_high <= new_low:
                new_high = new_low + 1
        else:
            if new_high <= new_low:
                new_high = new_low + 0.01

        new_ranges[param] = (new_low, new_high)

    return new_ranges


def _params_to_str(params):
    def format_value(v):
        if isinstance(v, tuple):
            # Format each element in the tuple
            formatted = ', '.join(f"{x}" if isinstance(x, int) else f"{x:.4f}" if isinstance(x, float) else str(x)
                                  for x in v)
            return f"({formatted})"
        elif isinstance(v, int):
            return f"{v}"
        elif isinstance(v, float):
            return f"{v:.4f}"
        else:
            return str(v)

    separator = ', ' if len(params) > 1 else ' '
    return '{' + separator.join(f"{k}: {format_value(v)}"
                                for k, v in params.items()) + '}'


def print_columns(text, n_cols=3, col_width=40):
    lines = text.strip().split('\n')
    rows = (len(lines) + n_cols - 1) // n_cols

    # Pad and reshape
    padded = lines + [''] * (rows * n_cols - len(lines))
    reshaped = np.array(padded).reshape(rows, n_cols, order='F')  # 'F' for column-major

    # Print with formatting
    for row in reshaped:
        print(''.join(s[:col_width].ljust(col_width) for s in row))


def _optimize_model(X, y, model_class, param_ranges: Dict, int_params: set,
                    model_name: str, test_size: float = 0.2, random_state: int = 42,
                    cv: int = 5, max_iterations: int = 5, n_jobs: int = -1, verbose=1) -> Dict[str, Any]:
    """
    Generic optimization function using multidimensional binary search for regression.
    """
    # Start timer
    start_time = time.time()

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    def evaluate_params(params: Dict) -> float:
        """Evaluate a parameter configuration using cross-validation."""
        model_params = params.copy()

        # Convert max_features_ratio to actual number if present
        if 'max_features_ratio' in model_params:
            ratio = model_params.pop('max_features_ratio')
            model_params['max_features'] = max(1, int(ratio * X_train.shape[1]))

        model_params['random_state'] = random_state

        model = model_class(**model_params)
        score = cross_val_score(model, X_train, y_train, cv=cv, scoring='r2', n_jobs=n_jobs).mean()
        return score

    # Initialize search
    current_ranges = param_ranges.copy()
    best_score = -np.inf
    best_params = None

    if verbose:
        print(f"Optimizing {model_name} with multidimensional binary search...")
        print(f"Initial search space: {param_ranges}\n")

    # Iterative refinement
    for iteration in range(max_iterations):

        # Generate grid points for this iteration
        grid_points = _get_grid_points(current_ranges, int_params, num_points=3)
        if verbose >= 1:
            print(f"Iteration {iteration + 1}/{max_iterations}: ", end="")
            print(f"{len(grid_points)} parameter combinations.")
            print(f"Current ranges: {_params_to_str(current_ranges)}")

        # Evaluate all combinations
        iteration_best_score = -np.inf
        iteration_best_params = None

        for i, params in enumerate(grid_points):
            score = evaluate_params(params)

            if score > iteration_best_score:
                iteration_best_score = score
                iteration_best_params = params

            # Print progress
            if verbose >= 1:
                end_char = "" if verbose == 1 else "\n"
                print(f"  Evaluated {i + 1}/{len(grid_points)} combinations, "
                      f"best score so far: {iteration_best_score:.4f}\r", end=end_char)

        if verbose >= 1:
            print()

        # Update global best
        if iteration_best_score > best_score:
            best_score = iteration_best_score
            best_params = iteration_best_params
            if verbose >= 1:
                print(f"New best score: {best_score:.4f}")
                print(f"Best params: {_params_to_str(best_params)}")
        elif verbose >= 1:
            print(f"No improvement over previous best: {best_score:.4f}")

        # Refine search space for next iteration
        if iteration < max_iterations - 1:
            current_ranges = _refine_search_space(current_ranges, best_params, int_params)
            if verbose:
                print()

    # Prepare final parameters
    final_params = best_params.copy()
    if 'max_features_ratio' in final_params:
        max_features_ratio = final_params.pop('max_features_ratio')
        final_params['max_features'] = max(1, int(max_features_ratio * X_train.shape[1]))
    final_params['random_state'] = random_state

    # Train final model
    if verbose:
        print("\nTraining final model with best parameters...")

    final_model = model_class(**final_params)
    final_model.fit(X_train, y_train)

    # Evaluate on train and test sets
    train_score = final_model.score(X_train, y_train)
    test_score = final_model.score(X_test, y_test)

    if verbose:
        print(f"Best parameters found: {_params_to_str(final_params)}")
        print(f"Best CV score: {best_score:.4f}")
        print(f"Training R²: {train_score:.4f}")
        print(f"Test R²: {test_score:.4f}")

    return {
        'best_params': final_params,
        'cv_score': best_score,
        'train_score': train_score,
        'test_score': test_score,
        'model': final_model,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'run_time': time.time() - start_time
    }


def optimize_linear_regression(X, y, test_size=0.2, random_state=42, cv=5, max_iterations=5, n_jobs=-1, verbose=1) -> Dict[str, Any]:
    """
    Optimize Linear Regression (no hyperparameters to tune, returns baseline).
    """
    start_time = time.time()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LinearRegression()
    cv_score = cross_val_score(model, X_train, y_train, cv=cv, scoring='r2', n_jobs=n_jobs).mean()

    model.fit(X_train, y_train)
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)

    if verbose:
        print("Linear Regression (no hyperparameters to optimize)")
        print(f"CV R²: {cv_score:.4f}")
        print(f"Training R²: {train_score:.4f}")
        print(f"Test R²: {test_score:.4f}")

    return {
        'best_params': {},
        'cv_score': cv_score,
        'train_score': train_score,
        'test_score': test_score,
        'model': model,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'run_time': time.time() - start_time
    }


def optimize_ridge(X, y, test_size=0.2, random_state=42, cv=5, max_iterations=5, n_jobs=-1, verbose=1) -> Dict[str, Any]:
    """
    Optimize Ridge Regression hyperparameters using multidimensional binary search.
    """
    param_ranges = {
        'alpha': (0.001, 100.0)
    }

    int_params = set()

    return _optimize_model(
        X, y,
        model_class=Ridge,
        param_ranges=param_ranges,
        int_params=int_params,
        model_name="Ridge Regression",
        test_size=test_size,
        random_state=random_state,
        cv=cv,
        max_iterations=max_iterations,
        n_jobs=n_jobs,
        verbose=verbose
    )


def optimize_lasso(X, y, test_size=0.2, random_state=42, cv=5, max_iterations=5, n_jobs=-1, verbose=1) -> Dict[str, Any]:
    """
    Optimize Lasso Regression hyperparameters using multidimensional binary search.
    """
    param_ranges = {
        'alpha': (0.001, 10.0)
    }

    int_params = set()

    return _optimize_model(
        X, y,
        model_class=Lasso,
        param_ranges=param_ranges,
        int_params=int_params,
        model_name="Lasso Regression",
        test_size=test_size,
        random_state=random_state,
        cv=cv,
        max_iterations=max_iterations,
        n_jobs=n_jobs,
        verbose=verbose
    )


def optimize_random_forest_regressor(X, y, test_size=0.2, random_state=42, cv=5, max_iterations=5, n_jobs=-1, verbose=1) -> Dict[str, Any]:
    """
    Optimize Random Forest Regressor hyperparameters using multidimensional binary search.
    """
    param_ranges = {
        'n_estimators': (10, 500),
        'max_depth': (1, 50),
        'min_samples_split': (2, 20),
        'min_samples_leaf': (1, 20),
        'max_features_ratio': (0.1, 1.0)
    }

    int_params = {'n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf'}

    return _optimize_model(
        X, y,
        model_class=RandomForestRegressor,
        param_ranges=param_ranges,
        int_params=int_params,
        model_name="Random Forest Regressor",
        test_size=test_size,
        random_state=random_state,
        cv=cv,
        max_iterations=max_iterations,
        n_jobs=n_jobs,
        verbose=verbose
    )


def optimize_gbm_regressor(X, y, test_size=0.2, random_state=42, cv=5, max_iterations=5, n_jobs=-1, verbose=1) -> Dict[str, Any]:
    """
    Optimize Gradient Boosting Regressor hyperparameters using multidimensional binary search.
    """
    param_ranges = {
        'n_estimators': (50, 500),
        'learning_rate': (0.01, 0.3),
        'max_depth': (1, 10),
        'min_samples_split': (2, 20),
        'min_samples_leaf': (1, 20),
        'subsample': (0.5, 1.0),
        'max_features_ratio': (0.1, 1.0)
    }

    int_params = {'n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf'}

    return _optimize_model(
        X, y,
        model_class=GradientBoostingRegressor,
        param_ranges=param_ranges,
        int_params=int_params,
        model_name="Gradient Boosting Regressor",
        test_size=test_size,
        random_state=random_state,
        cv=cv,
        max_iterations=max_iterations,
        n_jobs=n_jobs,
        verbose=verbose
    )


def optimize_xgbm_regressor(X, y, test_size=0.2, random_state=42, cv=5, max_iterations=5, n_jobs=-1, verbose=1) -> Dict[str, Any]:
    """
    Optimize XGBoost Regressor hyperparameters using multidimensional binary search.
    """
    param_ranges = {
        'n_estimators': (50, 500),
        'learning_rate': (0.01, 0.3),
        'max_depth': (1, 10),
        'min_child_weight': (1, 10),
        'subsample': (0.5, 1.0),
        'colsample_bytree': (0.5, 1.0)
    }

    int_params = {'n_estimators', 'max_depth', 'min_child_weight'}

    return _optimize_model(
        X, y,
        model_class=XGBRegressor,
        param_ranges=param_ranges,
        int_params=int_params,
        model_name="XGBoost Regressor",
        test_size=test_size,
        random_state=random_state,
        cv=cv,
        max_iterations=max_iterations,
        n_jobs=n_jobs,
        verbose=verbose
    )


def optimize_knn_regressor(X, y, test_size=0.2, random_state=42, cv=5, max_iterations=5, n_jobs=-1, verbose=1) -> Dict[str, Any]:
    """
    Optimize k-Nearest Neighbors Regressor hyperparameters using multidimensional binary search.
    """
    start_time = time.time()

    param_ranges = {
        'n_neighbors': (1, 50),
        'weights': ['uniform', 'distance'],
        'p': [1, 2]
    }

    int_params = {'n_neighbors'}

    def evaluate_params_knn(params: Dict) -> float:
        """Evaluate kNN parameter configuration using cross-validation."""
        model_params = params.copy()
        model = KNeighborsRegressor(**model_params)

        X_train = evaluate_params_knn.X_train
        y_train = evaluate_params_knn.y_train
        cv_val = evaluate_params_knn.cv
        n_jobs = evaluate_params_knn.n_jobs

        score = cross_val_score(model, X_train, y_train, cv=cv_val, scoring='r2', n_jobs=n_jobs).mean()
        return score

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    evaluate_params_knn.X_train = X_train
    evaluate_params_knn.y_train = y_train
    evaluate_params_knn.cv = cv
    evaluate_params_knn.n_jobs = n_jobs

    best_score = -np.inf
    best_params = None

    if verbose:
        print("Optimizing k-Nearest Neighbors Regressor with multidimensional binary search...")
        print(f"Initial search space: {param_ranges}")

    for weights in param_ranges['weights']:
        for p in param_ranges['p']:
            if verbose > 1:
                print()
            if verbose > 0:
                print(f"Testing weights='{weights}', p={p}")

            temp_ranges = {'n_neighbors': param_ranges['n_neighbors']}
            current_ranges = temp_ranges.copy()
            iteration_best_score = -np.inf
            iteration_best_params = None

            for iteration in range(max_iterations):
                if verbose > 1:
                    print(f"  Iteration {iteration + 1}/{max_iterations}: ", end="")

                grid_points = _get_grid_points(current_ranges, int_params, num_points=3)

                for params in grid_points:
                    params['weights'] = weights
                    params['p'] = p
                    score = evaluate_params_knn(params)

                    if score > iteration_best_score:
                        iteration_best_score = score
                        iteration_best_params = params

                if verbose > 1:
                    print(f"    Best n_neighbors: {iteration_best_params['n_neighbors']}, Score: {iteration_best_score:.4f}")

                if iteration < max_iterations - 1:
                    current_ranges = _refine_search_space(
                        current_ranges,
                        {'n_neighbors': iteration_best_params['n_neighbors']},
                        int_params
                    )

            if iteration_best_score > best_score:
                best_score = iteration_best_score
                best_params = iteration_best_params

    if verbose:
        print("Training final model with best parameters...")

    final_model = KNeighborsRegressor(**best_params)
    final_model.fit(X_train, y_train)

    train_score = final_model.score(X_train, y_train)
    test_score = final_model.score(X_test, y_test)

    if verbose:
        print(f"Best parameters found: {best_params}")
        print(f"Best CV score: {best_score:.4f}")
        print(f"Training R²: {train_score:.4f}")
        print(f"Test R²: {test_score:.4f}")

    return {
        'best_params': best_params,
        'cv_score': best_score,
        'train_score': train_score,
        'test_score': test_score,
        'model': final_model,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'run_time': time.time() - start_time
    }


def optimize_svr(X, y, test_size=0.2, random_state=42, cv=5, max_iterations=5, n_jobs=-1, verbose=1) -> Dict[str, Any]:
    """
    Optimize Support Vector Regression (RBF kernel) hyperparameters using multidimensional binary search.
    """
    from sklearn.base import BaseEstimator, RegressorMixin

    param_ranges = {
        'C': (0.1, 100.0),
        'gamma': (0.001, 1.0),
        'epsilon': (0.01, 1.0)
    }

    int_params = set()

    class SVRWrapper(BaseEstimator, RegressorMixin):
        def __init__(self, C=1.0, gamma=0.1, epsilon=0.1, random_state=42):
            self.C = C
            self.gamma = gamma
            self.epsilon = epsilon
            self.random_state = random_state

        def fit(self, X, y):
            self.model_ = SVR(kernel='rbf', C=self.C, gamma=self.gamma, epsilon=self.epsilon)
            self.model_.fit(X, y)
            return self

        def predict(self, X):
            return self.model_.predict(X)

    result = _optimize_model(
        X, y,
        model_class=SVRWrapper,
        param_ranges=param_ranges,
        int_params=int_params,
        model_name="Support Vector Regression",
        test_size=test_size,
        random_state=random_state,
        cv=cv,
        max_iterations=max_iterations,
        n_jobs=n_jobs,
        verbose=verbose
    )

    result['model'] = result['model'].model_
    return result


def optimize_linear_svr(X, y, test_size=0.2, random_state=42, cv=5, max_iterations=5, n_jobs=-1, verbose=1) -> Dict[str, Any]:
    """
    Optimize Linear Support Vector Regression hyperparameters using multidimensional binary search.
    """
    from sklearn.base import BaseEstimator, RegressorMixin

    param_ranges = {
        'C': (0.1, 100.0),
        'epsilon': (0.01, 1.0)
    }

    int_params = set()

    class LinearSVRWrapper(BaseEstimator, RegressorMixin):
        def __init__(self, C=1.0, epsilon=0.1, random_state=42):
            self.C = C
            self.epsilon = epsilon
            self.random_state = random_state

        def fit(self, X, y):
            self.model_ = LinearSVR(C=self.C, epsilon=self.epsilon,
                                    random_state=self.random_state, max_iter=2000)
            self.model_.fit(X, y)
            return self

        def predict(self, X):
            return self.model_.predict(X)

    result = _optimize_model(
        X, y,
        model_class=LinearSVRWrapper,
        param_ranges=param_ranges,
        int_params=int_params,
        model_name="Linear Support Vector Regression",
        test_size=test_size,
        random_state=random_state,
        cv=cv,
        max_iterations=max_iterations,
        n_jobs=n_jobs,
        verbose=verbose
    )

    result['model'] = result['model'].model_
    return result


def get_feature_coefficients(X, model_output):
    """
    Extract feature coefficients/importances from a trained regression model.

    Parameters:
    -----------
    X : pandas.DataFrame
        Independent variables DataFrame with feature names as columns
    model_output : dict or sklearn model
        Output from hp_optimizer optimize functions

    Returns:
    --------
    list of tuples : List of (feature_name, coefficient/importance) tuples sorted in descending order
    """
    model = model_output['model'] if isinstance(model_output, dict) else model_output

    if hasattr(model, 'coef_'):
        values = model.coef_
    elif hasattr(model, 'feature_importances_'):
        values = model.feature_importances_
    else:
        raise ValueError("Model does not support feature importance extraction")

    feature_pairs = list(zip(X.columns, values))
    feature_pairs.sort(key=lambda x: abs(x[1]), reverse=True)
    return feature_pairs

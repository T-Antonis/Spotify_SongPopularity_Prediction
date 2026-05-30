import joblib
from sklearn import tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from config import DATA_PATH, MODEL_DIR
from data_preprocessing import load_dataset, preprocess_data


def baseline_models():
    return [
        KNeighborsClassifier(),
        LogisticRegression(max_iter=1000),
        MLPClassifier(max_iter=1000),
        SVC(),
        tree.DecisionTreeClassifier(),
        RandomForestClassifier(),
    ]


def train_baselines(X_train, y_train, X_val, y_val):
    trained_models = []

    for model in baseline_models():
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        trained_models.append(model)

        print("\n", model)
        print("F1-score:", f"{f1_score(y_val, preds):.5f}")
        print(classification_report(y_val, preds))

    return trained_models


def tune_models(X_train, y_train):
    grids = []

    search_spaces = [
        (
            KNeighborsClassifier(),
            {
                "n_neighbors": [3, 5, 7],
                "metric": ["euclidean", "manhattan"],
            },
        ),
        (
            LogisticRegression(max_iter=1000),
            {
                "penalty": ["l2"],
                "C": [1, 10, 100, 1000, 10000],
            },
        ),
        (
            MLPClassifier(max_iter=1000),
            {
                "hidden_layer_sizes": [(50,), (100,), (64, 32)],
                "activation": ["relu", "tanh"],
                "alpha": [0.0001, 0.001],
                "solver": ["adam"],
                "batch_size": [1024],
                "learning_rate_init": [0.001, 0.01],
            },
        ),
        (
            SVC(),
            {
                "C": [1, 10, 100, 1000],
                "kernel": ["rbf"],
                "gamma": [0.001, 0.0001],
            },
        ),
        (
            tree.DecisionTreeClassifier(),
            {
                "criterion": ["gini", "entropy"],
                "splitter": ["best", "random"],
                "max_depth": [None, 5, 10, 20, 30],
                "min_samples_split": [2, 10, 100, 500],
                "min_samples_leaf": [1, 20, 50, 100],
            },
        ),
        (
            RandomForestClassifier(),
            {
                "n_estimators": [100, 200],
                "criterion": ["gini", "entropy"],
                "max_depth": [None, 5, 10, 20, 30],
                "class_weight": ["balanced"],
                "min_samples_split": [2, 10, 100, 500],
                "min_samples_leaf": [1, 20, 50, 100],
            },
        ),
    ]

    for estimator, search_space in search_spaces:
        grid = GridSearchCV(estimator, search_space, scoring="f1", cv=5, n_jobs=-1)
        grid.fit(X_train, y_train)
        grids.append(grid)

        print("\nBest parameters:", grid.best_params_)
        print("Best estimator:", grid.best_estimator_)

    return grids


def evaluate_models(models, X, y, label):
    print(f"\n{label}")
    results = []

    for model in models:
        preds = model.predict(X)
        score = f1_score(y, preds)
        results.append((model.__class__.__name__, score))

        print("\n", model)
        print("F1-score:", f"{score:.5f}")
        print(classification_report(y, preds))
        print("Confusion matrix:")
        print(confusion_matrix(y, preds))

    return results


def run_training():
    df = load_dataset(DATA_PATH)
    data = preprocess_data(df)

    print("\nBaseline model comparison")
    train_baselines(
        data["X_trainval_processed"],
        data["y_trainval"],
        data["X_val_processed"],
        data["y_val"],
    )

    print("\nHyperparameter tuning")
    grids = tune_models(data["X_trainval_processed"], data["y_trainval"])
    best_models = [grid.best_estimator_ for grid in grids]

    evaluate_models(
        best_models,
        data["X_val_processed"],
        data["y_val"],
        "Tuned validation results",
    )

    final_results = evaluate_models(
        best_models,
        data["X_test_processed"],
        data["y_test"],
        "Final test results",
    )

    best_model_name, _ = max(final_results, key=lambda item: item[1])
    best_model = next(model for model in best_models if model.__class__.__name__ == best_model_name)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    joblib.dump(data["preprocessor"], MODEL_DIR / "preprocessor.joblib")

    return best_model


if __name__ == "__main__":
    run_training()

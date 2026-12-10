
import time
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from intelligence.dataset_generator import (
    generate_dataset,
    FEATURES,
    FAULTS
)


def train_model(
    samples_per_class=100,
    progress_callback=None
):

    start = time.perf_counter()

    # Independent training dataset
    train_data = generate_dataset(
        samples_per_class=samples_per_class,
        seed=1000,
        progress_callback=progress_callback
    )

    # Independent testing dataset
    test_data = generate_dataset(
        samples_per_class=max(
            20, samples_per_class // 4
        ),
        seed=100000
    )

    X_train = train_data[FEATURES]
    y_train = train_data["condition"]

    X_test = test_data[FEATURES]
    y_test = test_data["condition"]

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        random_state=42,
        n_jobs=2,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(
            y_test, predictions
        ),

        "precision": precision_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),

        "recall": recall_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),

        "f1": f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),

        "training_samples": len(train_data),

        "testing_samples": len(test_data),

        "execution_time":
            time.perf_counter() - start
    }

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance":
            model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=FAULTS
    )

    report = pd.DataFrame(
        classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )
    ).T

    return {
        "model": model,
        "metrics": metrics,
        "importance": importance,
        "matrix": matrix,
        "report": report,
        "train_data": train_data,
        "test_data": test_data
    }


def diagnose_signal(model, features):

    data = pd.DataFrame(
        [features]
    )[FEATURES]

    prediction = model.predict(data)[0]

    probabilities = model.predict_proba(
        data
    )[0]

    return {
        "prediction": prediction,
        "confidence": float(
            max(probabilities)
        ),
        "probabilities": {
            str(label): float(value)
            for label, value in zip(
                model.classes_,
                probabilities
            )
        }
    }


if __name__ == "__main__":

    result = train_model(50)

    print("\nMODEL EVALUATION\n")

    for key, value in result["metrics"].items():

        print(f"{key}: {value}")

    print("\nConfusion Matrix:")

    print(result["matrix"])

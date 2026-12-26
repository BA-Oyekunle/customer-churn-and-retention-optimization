from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_PATH = PROJECT_ROOT / "models"


def load_calibrated_models():
    return {
        "Logistic Regression": joblib.load(
            MODELS_PATH / "logistic_regression_calibrated_model.joblib"
        ),
        "Random Forest": joblib.load(
            MODELS_PATH / "random_forest_calibrated_model.joblib"
        ),
        "Gradient Boosting": joblib.load(
            MODELS_PATH / "gradient_boosting_calibrated_model.joblib"
        )
    }


def load_prediction_pipelines():
    return {
        "Logistic Regression": joblib.load(
            MODELS_PATH / "logistic_regression_pipeline.joblib"
        ),
        "Random Forest": joblib.load(
            MODELS_PATH / "random_forest_pipeline.joblib"
        ),
        "Gradient Boosting": joblib.load(
            MODELS_PATH / "gradient_boosting_pipeline.joblib"
        )
    }


def load_segmentation_artifacts():
    preprocessor = joblib.load(
        MODELS_PATH / "segmentation_preprocessor.joblib"
    )

    model = joblib.load(
        MODELS_PATH / "customer_segmentation_kmeans.joblib"
    )

    return preprocessor, model
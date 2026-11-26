"""Call with separate, preprocessed train, calibration and prediction frames."""
from sc_hbrb import ConformalCalibrator, fit_model


def predict_stress(train, calibration, features):
    model = fit_model(train, profile="stress")
    calibration_beliefs, _ = model.predict_beliefs(calibration)
    calibrator = ConformalCalibrator(alpha=0.10).fit(
        calibration_beliefs, calibration["stress_level"].to_numpy()
    )
    predictions, beliefs, _ = model.predict(features)
    return predictions, calibrator.predict_sets(beliefs)

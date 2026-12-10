import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def regression_metrics(actual, forecast):
    mae = mean_absolute_error(actual, forecast)
    rmse = np.sqrt(mean_squared_error(actual, forecast))
    return {"MAE": mae, "RMSE": rmse, "R2": r2_score(actual, forecast),
            "nMAE": mae / actual.mean() if actual.mean() > 0 else np.nan,
            "nRMSE": rmse / actual.mean() if actual.mean() > 0 else np.nan}

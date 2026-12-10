from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor


def make_base_models():
    return {
        "elastic_net": ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10_000),
        "random_forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=2
        ),
        "xgboost": XGBRegressor(
            objective="reg:squarederror",
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
            n_jobs=2,
        ),
        "svr": TransformedTargetRegressor(
            regressor=SVR(kernel="rbf", C=5.0, epsilon=0.1),
            transformer=StandardScaler(),
        ),
    }

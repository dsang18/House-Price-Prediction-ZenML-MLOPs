from abc import ABC, abstractmethod
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.base import RegressorMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ModelBuildingStrategy(ABC):
    @abstractmethod
    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> RegressorMixin:
        pass


class LinearRegressionStrategy(ModelBuildingStrategy):
    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        if not isinstance(X_train, pd.DataFrame) or not isinstance(y_train, pd.Series):
            raise TypeError("X_train and y_train must be pandas DataFrames or Series")
        
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", LinearRegression()),
            ]
        )
        pipeline.fit(X_train, y_train)
        return pipeline


class Model_Builder:
    def __init__(self, strategy:ModelBuildingStrategy):
        self.strategy = strategy
    
    def set_strategy(self, strategy:ModelBuildingStrategy):
        self.strategy = strategy
    
    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series):
        return self.strategy.build_and_train_model(X_train, y_train)
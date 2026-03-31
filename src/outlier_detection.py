from abc import ABC, abstractmethod
import pandas as pd

class OutlierDetectionStrategy(ABC):
    @abstractmethod
    def detect_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        pass


class ZScoreOutlierDetection(OutlierDetectionStrategy):
    def __init__(self, threshold=3):
        self.threshold = threshold

    def detect_outliers(self, df: pd.DataFrame):
        z_scores = (df - df.mean()) / df.std()
        outliers = z_scores.abs() > self.threshold
        return outliers

class IQROutlierDetection(OutlierDetectionStrategy):
    def __init__(self, threshold=1.5):
        self.threshold = threshold

    def detect_outliers(self, df: pd.DataFrame):
        Q1 = df.quantile(0.25)
        Q3 = df.quantile(0.75)
        IQR = Q3 - Q1
        outliers = ((df < (Q1 - self.threshold * IQR)) | (df > (Q3 + self.threshold * IQR))).any(axis=1)
        return outliers
    

class OutlierDetector:
    def __init__(self, strategy: OutlierDetectionStrategy):
        self.strategy = strategy
    
    def set_strategy(self, strategy: OutlierDetectionStrategy):
        self.strategy = strategy
    
    def execute_analysis(self, df: pd.DataFrame):
        return self.strategy.detect_outliers(df)

    def remove_outliers(self, df: pd.DataFrame):
        outliers = self.execute_analysis(df)
        df_cleaned = df[~outliers]
        return df_cleaned
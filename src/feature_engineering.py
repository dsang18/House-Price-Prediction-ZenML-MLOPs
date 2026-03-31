from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from abc import ABC, abstractmethod
import pandas as pd
import numpy as np



class FeatureEngineeringStrategy(ABC):
    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        pass


class LogTranformation(FeatureEngineeringStrategy):

    def __init__(self, features:list):
        self.features = features

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_transformed = df.copy()
        for feature in self.features:
            df_transformed[feature] = np.log1p(df_transformed[feature])
        return df_transformed
    

class StandardScaling(FeatureEngineeringStrategy):
    def __init__(self, features:list):
        self.features = features
        self.scaler = StandardScaler()

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_scaled = df.copy()
        df_scaled[self.features] = self.scaler.fit_transform(df_scaled[[self.features]])
        return df_scaled

class MinMaxScaling(FeatureEngineeringStrategy):
    def __init__(self, features:list):
        self.features = features
        self.scaler = MinMaxScaler()
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_scaled = df.copy()
        df_scaled[self.features] = self.scaler.fit_transform(df_scaled[[self.features]])
        return df_scaled

class OneHotEncoding(FeatureEngineeringStrategy):
    def __init__(self, features:list):
        self.features = features
        self.encoder = OneHotEncoder(sparse_output=False)
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_encoded = df.copy()
        encoded_features = self.encoder.fit_transform(df_encoded[self.features])
        encoded_df = pd.DataFrame(encoded_features, columns=self.encoder.get_feature_names_out(self.features))
        df_encoded = pd.concat([df_encoded, encoded_df], axis=1)
        df_encoded = df_encoded.drop(self.features, axis=1)
        return df_encoded
    
class FeatureEngineer:
    def __init__(self, strategy: FeatureEngineeringStrategy):
        self.strategy = strategy

    def set_strategy(self, strategy: FeatureEngineeringStrategy):
        self.strategy = strategy

    def execute_analysis(self, df: pd.DataFrame):
        return self.strategy.transform(df)

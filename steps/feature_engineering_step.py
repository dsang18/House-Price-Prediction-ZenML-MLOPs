import pandas as pd
from src.feature_engineering import FeatureEngineer, StandardScaling, MinMaxScaling, LogTranformation, OneHotEncoding
from zenml import step

@step
def feature_engineering_step(df: pd.DataFrame, strategy: str = "log", features: list = []) -> pd.DataFrame:
    if strategy == "log":
        engineer = FeatureEngineer(LogTranformation(features))
    elif strategy == "standard_scaling":
        engineer = FeatureEngineer(StandardScaling(features))
    elif strategy == "minmax_scaling":
        engineer = FeatureEngineer(MinMaxScaling(features))
    elif strategy == "onehot_encoding":
        engineer = FeatureEngineer(OneHotEncoding(features))
        
    transformed_df = engineer.execute_analysis(df)
    return transformed_df
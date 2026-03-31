import pandas as pd
from src.handle_missing_values import MissingValuesHandler, DropMissingValuesStrategy, FillMissingValuesStrategy
from zenml import step


@step
def handle_missing_values_step(df: pd.DataFrame, strategy: str = "mean") -> pd.DataFrame:
    
    if strategy == "drop":
        missing_values_handler = MissingValuesHandler(DropMissingValuesStrategy())
    elif strategy in ["mean", "median", "mode", "constant"]:
        missing_values_handler = MissingValuesHandler(FillMissingValuesStrategy())
    
    df = missing_values_handler.execute_analysis(df)

    return df
import pandas as pd
from abc import ABC, abstractmethod


class MissingValuesHandlingStrategy(ABC):
    @abstractmethod
    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        pass

class DropMissingValuesStrategy(MissingValuesHandlingStrategy):
    def __init__(self, axis=0, thresh=None) -> None:
        self.axis = axis
        self.thresh = thresh

    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.dropna(axis=self.axis, thresh=self.thresh)
    

class FillMissingValuesStrategy(MissingValuesHandlingStrategy):
    def __init__(self, method="mean", fill_value=None) -> None:
        self.method = method
        self.fill_value = fill_value

    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        df_cleaned = df.copy()
        if self.method == "mean":
            numeric_columns = df.select_dtypes(include="number").columns
            df_cleaned[numeric_columns] = df_cleaned[numeric_columns].fillna(
                df_cleaned[numeric_columns].mean()
                )
        
        elif self.method == "median":
            numeric_columns = df.select_dtypes(include="number").columns
            df_cleaned[numeric_columns] = df_cleaned[numeric_columns].fillna(
                df_cleaned[numeric_columns].median()
                )
            
        elif self.method == "mode":
            numeric_columns = df.select_dtypes(include="number").columns
            df_cleaned[numeric_columns] = df_cleaned[numeric_columns].fillna(
                df_cleaned[numeric_columns].mode()
                )
        
        elif self.method == "constant":
            df_cleaned = df_cleaned.fillna(self.fill_value)
        
        return df_cleaned

    
class MissingValuesHandler:
    def __init__(self, strategy: MissingValuesHandlingStrategy):
        self.strategy = strategy

    def set_strategy(self, strategy: MissingValuesHandlingStrategy):
        self.strategy = strategy

    def execute_analysis(self, df: pd.DataFrame):
        return self.strategy.handle(df)
        
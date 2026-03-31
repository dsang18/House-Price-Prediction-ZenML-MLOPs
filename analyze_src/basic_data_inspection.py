from abc import ABC, abstractmethod
import pandas as pd

class DataInspectionStrategy(ABC):
    @abstractmethod
    def inspect_data(self, df: pd.DataFrame):
        """Abstract method to inspect data"""
        pass

class DataTypesInspectionStrategy(DataInspectionStrategy):
    def inspect_data(self, df: pd.DataFrame):
        print("\nData Types and Not-Null Counts")
        print(df.info())

class SummaryStatisticsInspectionStrategy(DataInspectionStrategy):
    def inspect_data(self, df: pd.DataFrame):
        print("\nSummary Statistics (Numerical Features)")
        print(df.describe())
        print("\nSummary Statistics (Categorical Features)")
        print(df.describe(include=["object"]))

class DataInspector:
    def __init__(self, strategy:DataInspectionStrategy):
        self.strategy = strategy

    def set_strategy(self, strategy:DataInspectionStrategy):
        self.strategy = strategy
    
    def perform_inspection(self, df: pd.DataFrame):
        self.strategy.inspect_data(df)
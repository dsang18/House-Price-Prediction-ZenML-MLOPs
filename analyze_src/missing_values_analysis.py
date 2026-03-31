from abc import ABC, abstractmethod
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class MissingValuesAnalysisTemplate(ABC):
    def analyze(self, df: pd.DataFrame):
        """Perform a complete missing value analysis"""
        self.identify_missing_values(df)
        self.visualize_missing_values(df)

    @abstractmethod
    def identify_missing_values(self, df: pd.DataFrame):
        pass
    @abstractmethod
    def visualize_missing_values(self, df: pd.DataFrame):
        pass


class SimpleMissingValueAnalysis(MissingValuesAnalysisTemplate):

    def identify_missing_values(self, df: pd.DataFrame):
        print("\nMissing Values Analysis:")
        missing_values = df.isnull().sum()
        print(missing_values[missing_values > 0])

    def visualize_missing_values(self, df: pd.DataFrame):
        print("\nVisualization of Missing Values:")
        plt.figure(figsize=(12,8))
        sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
        plt.title("Missing Values Heatmap")
        plt.show()
        

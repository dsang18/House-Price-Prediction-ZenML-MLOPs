from abc import ABC, abstractmethod
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class BivariateAnalysisStrategy(ABC):
    @abstractmethod
    def analyze(self, df:pd.DataFrame, feature1:str, feature2:str):
        pass

class NumericalVsNumericalAnalsysis(BivariateAnalysisStrategy):
    def analyze(self, df: pd.DataFrame, feature1:str, feature2:str):
        """
        Perform Bivariate analysis for a numerical feature using a histogram and a boxplot.
        """
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        sns.scatterplot(x=feature1, y=feature2,data=df)
        plt.title(f"{feature1} vs {feature2}")
        plt.xlabel(feature1)
        plt.ylabel(feature2)
        plt.tight_layout()
        plt.show()

class CategoricalVsNumericalAnalysis(BivariateAnalysisStrategy):
    def analyze(self, df: pd.DataFrame, feature1: str, feature2: str):
        """
        Perform Bivariate analysis for a categorical feature using a count plot.
        """
        plt.figure(figsize=(5, 3))
        sns.boxplot(x=feature1, y=feature2, data=df, palette="viridis")
        plt.title(f"{feature1} vs {feature2}")
        plt.xlabel(feature1)
        plt.ylabel(feature2)
        # plt.xticks(rotation=45)
        plt.show()

class BivariateAnalyzer:
    def __init__(self, strategy: BivariateAnalysisStrategy):
        self.strategy = strategy

    def set_strategy(self, strategy: BivariateAnalysisStrategy):
        self.strategy = strategy

    def execute_analysis(self, df: pd.DataFrame, feature1: str, feature2: str):
        self.strategy.analyze(df, feature1, feature2)

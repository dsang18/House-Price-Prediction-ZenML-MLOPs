from abc import ABC, abstractmethod
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class UnivariateAnalysisStrategy(ABC):
    @abstractmethod
    def analyze(self, df:pd.DataFrame, feature:str):
        pass

class NumericalUnivariateAnalysis(UnivariateAnalysisStrategy):
    def analyze(self, df: pd.DataFrame, feature: str):
        """
        Perform univariate analysis for a numerical feature using a histogram and a boxplot.
        """
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        sns.histplot(x=feature, data=df,kde=True, bins=30)
        plt.title(f"Distribution of {feature}")
        plt.xlabel(feature)
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()

class CategoricalUnivariateAnalysis(UnivariateAnalysisStrategy):
    def analyze(self, df: pd.DataFrame, feature: str):
        """
        Perform univariate analysis for a categorical feature using a count plot.
        """
        plt.figure(figsize=(5, 3))
        sns.countplot(x=feature, data=df, palette="viridis")
        plt.title(f"Distribution of {feature}")
        plt.xticks(rotation=45)
        plt.show()

class UnivariateAnalyzer:
    def __init__(self, strategy: UnivariateAnalysisStrategy):
        self.strategy = strategy

    def set_strategy(self, strategy: UnivariateAnalysisStrategy):
        self.strategy = strategy

    def execute_analysis(self, df: pd.DataFrame, feature: str):
        self.strategy.analyze(df, feature)

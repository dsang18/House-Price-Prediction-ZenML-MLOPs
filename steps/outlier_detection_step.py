import pandas as pd
from src.outlier_detection import OutlierDetector, ZScoreOutlierDetection, IQROutlierDetection
from zenml import step

@step
def outlier_detection_step(df: pd.DataFrame, strategy: str = "IQR") -> pd.DataFrame:
    df_numeric = df.select_dtypes(include=[int, float])
    if strategy == "IQR":
        detector = OutlierDetector(IQROutlierDetection())
    elif strategy == "zscore":
        detector = OutlierDetector(ZScoreOutlierDetection())
    
    outliers = detector.execute_analysis(df_numeric)
    df_no_outliers = detector.remove_outliers(df_numeric)
    
    return df_no_outliers
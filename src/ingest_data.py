import os
import zipfile
from abc import ABC, abstractmethod
import pandas as pd

EXTRACTED_DATA_PATH = fr"..\extracted_data_path"

class DataIngestor(ABC):
    @abstractmethod
    def ingest_data(self, file_path: str) -> pd.DataFrame:
        """Abstract method to ingest data from a given file"""
        pass

class ZipDataIngestor(DataIngestor):
    def ingest_data(self, file_path: str) -> pd.DataFrame:
        
        # Ensure the is file is a zip
        if not file_path.endswith(".zip"):
            raise ValueError("File must be a zip file")
        
        # Extract the zip file to extracted_data folder
        with zipfile.ZipFile(file_path, 'r') as zip_ref:
            zip_ref.extractall(EXTRACTED_DATA_PATH)
        
        extracted_files = os.listdir(EXTRACTED_DATA_PATH)
        csv_files = [file for file in extracted_files if file.endswith(".csv")]

        if len(csv_files)==0:
            raise FileNotFoundError("No CSV files found in the zip file")
        elif len(csv_files)>1:
            raise ValueError("More than one CSV file found in the zip file")

        csv_file_path = os.path.join(EXTRACTED_DATA_PATH, csv_files[0])
        df = pd.read_csv(csv_file_path)
        return df

class DataIngestorFactory:
    @staticmethod
    def get_data_ingestor(file_extension: str) -> DataIngestor:
        if file_extension == ".zip":
            return ZipDataIngestor()
        else:
            raise ValueError(f"Unsupported file extension {file_extension}")
        
if __name__ == "__main__":
    file_path = fr"..\data\archive.zip"
    file_extension = os.path.splitext(file_path)[1]
    data_ingestor = DataIngestorFactory.get_data_ingestor(file_extension)
    df = data_ingestor.ingest_data(file_path)
    print(df.head())
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation

if __name__ == "__main__":
    
    print("STEP 1: Data Ingestion")
    ingestion = DataIngestion()
    train_path, test_path = ingestion.initiate_data_ingestion()

    print("Train Path:", train_path)
    print("Test Path:", test_path)


    print("\nSTEP 2: Data Transformation")
    transformation = DataTransformation()

    train_arr, test_arr, preprocessor = transformation.initiate_data_transformation(
        train_path, test_path
    )

    print("Transformation Done ✅")

    print("Train Shape:", train_arr[0].shape)
    print("Test Shape:", test_arr[0].shape)

    print("Preprocessor:", type(preprocessor))
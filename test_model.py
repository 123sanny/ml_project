from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

if __name__ == "__main__":
    
    print("STEP 1: Ingestion")
    ingestion = DataIngestion()
    train_path, test_path = ingestion.initiate_data_ingestion()

    print("\nSTEP 2: Transformation")
    transformation = DataTransformation()
    train_arr, test_arr, preprocessor = transformation.initiate_data_transformation(
        train_path, test_path
    )

    print("\nSTEP 3: Model Training")
    trainer = ModelTrainer()
    best_model, score = trainer.initiate_model_trainer(train_arr, test_arr)

    print("\nFINAL RESULT")
    print("Best Model:", best_model)
    print("Score:", score)
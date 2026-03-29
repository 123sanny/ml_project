import sys
import os
import pickle
import pandas as pd
from dataclasses import dataclass

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from src.exception import CustomException
from  src.logger import logging

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join("artifacts","preprocessor.pkl")


class DataTransformation:
    def __init__(self):
        self.config = DataTransformationConfig()

    # ✅ FIXED METHOD NAME
    def get_data_transformer_object(self, df):
        try:
            numerical_columns = df.select_dtypes(exclude="object").columns
            categorical_columns = df.select_dtypes(include="object").columns

            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ("scaler", StandardScaler(with_mean=False))
                ]
            )

            preprocessor = ColumnTransformer(
                [
                    ("num", num_pipeline, numerical_columns),
                    ("cat", cat_pipeline, categorical_columns)
                ]
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    # ✅ MAIN METHOD
    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            target_column = train_df.columns[-1]

            X_train = train_df.drop(columns=[target_column])
            y_train = train_df[target_column]

            X_test = test_df.drop(columns=[target_column])
            y_test = test_df[target_column]

            # ✅ correct call
            preprocessor = self.get_data_transformer_object(X_train)

            # ✅ correct transformation
            X_train = preprocessor.fit_transform(X_train)
            X_test = preprocessor.transform(X_test)

            # ✅ SAVE PREPROCESSOR
            os.makedirs("artifacts", exist_ok=True)
            with open(self.config.preprocessor_obj_file_path, "wb") as f:
                pickle.dump(preprocessor, f)

            return (
                (X_train, y_train),
                (X_test, y_test),
                preprocessor
            )

        except Exception as e:
            raise CustomException(e, sys)
import sys
import os
import pickle
from dataclasses import dataclass

from sklearn.linear_model import LinearRegression
from sklearn.tree import  DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from src.exception import CustomException
from src.logger import logging

@dataclass

class ModelTrainerConfig:
    trained_model_file_path =os.path.join("artifacts" , "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.config =ModelTrainerConfig()
        

    def evaluate_models(self,X_train , y_train, X_test, y_test):
        models={
            "LinearRegression":LinearRegression(),
            "DecisionTree":DecisionTreeRegressor(),
            "RandomForest":RandomForestRegressor()

        }
        report ={}
        for name ,model in models.items():
            model.fit(X_train,y_train)
            score =model.score(X_test,y_test)
            report[name] =score
        return report
    def initiate_model_trainer(self,train_arr , test_arr):
        try:
            logging.info("Model Training Started")
           # ✅ tuple unpacking
            X_train, y_train = train_arr
            X_test, y_test = test_arr

            model_report =self.evaluate_models(X_train, y_train , X_test ,y_test)
            
            print("Model Report:" , model_report)

            #Best Model Select
            best_model_name=max(model_report, key=model_report.get)
            best_score =model_report[best_model_name]

            print("Best Model:",best_model_name)
            print("Bets Sciore:" , best_score)

            #Best Model retrain
            if best_model_name == "LinearRegression":
                best_model =LinearRegression()
            elif best_model_name == "DecisionTree":
                best_model = DecisionTreeRegressor()
            else:
                best_model = RandomForestRegressor()
            
            best_model.fit(X_train,y_train)

            os.makedirs("artifacts",exist_ok=True)
            with open(self.config.trained_model_file_path, "wb") as f:
                pickle.dump(best_model,f)
            print("Model Saved")

            return best_model_name,best_score
          

        except Exception as e:
            raise CustomException(e, sys)
        


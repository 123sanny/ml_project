from flask import Flask , request, jsonify
import pickle
import pandas as pd


app = Flask(__name__)

model =pickle.load(open("artifacts/model.pkl","rb"))

preprocessor = pickle.load(open("artifacts/preprocessor.pkl","rb"))
@app.route("/")
def home():
    return "ML App Running 🚀"


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data =request.get_json()
        df =pd.DataFrame([data])
        df = preprocessor.transform(df)
        prediction =model.predict(df)
        return jsonify({
            "prediction":prediction.tolist()

        })
    except Exception as e:
        return jsonify({"error":str(e)})
    
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
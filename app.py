from flask import Flask, render_template, request
import pickle
import numpy as np
import os
app = Flask(__name__)
# Load model
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
with open(model_path, "rb") as f:
    model = pickle.load(f)
#  NEW user-input features (7 only)
feature_names = [
    "Sample_Serial_Number",
    "Location_of_Measuring_Points",
    "Temperature",
    "Residual_Gas_Content",
    "Wind_Speed",
    "O2_Concentration",
    "CO_Concentration"
]
#  Color + Label mapping
prediction_info = {
    1: ("Safe and Controllable", "green"),
    2: ("Moderate", "orange"),
    3: ("Danger", "red"),
    4: ("Very Dangerous", "darkred")
}
@app.route("/")
def home():
    return render_template("index.html", feature_names=feature_names)
@app.route("/predict", methods=["POST"])
def predict():
    #  Step 1 — read 7 user inputs
    s_no = float(request.form["Sample_Serial_Number"])
    loc = float(request.form["Location_of_Measuring_Points"])
    temp = float(request.form["Temperature"])
    gas = float(request.form["Residual_Gas_Content"])
    wind = float(request.form["Wind_Speed"])
    o2 = float(request.form["O2_Concentration"])
    co = float(request.form["CO_Concentration"])
    #  Step 2 — compute missing 3 features automatically
    o2_depletion = 21 - o2
    co_o2_ratio = co / o2 if o2 != 0 else 0
    temp_rg = temp * gas
    #  Step 3 — Full 10 features in same exact order as model training
    full_features = [
        s_no,
        loc,
        temp,
        gas,
        wind,
        o2,
        co,
        o2_depletion,
        co_o2_ratio,
        temp_rg
    ]
    #  Step 4 — Predict
    prediction = int(model.predict([full_features])[0])
    label, color = prediction_info.get(prediction, ("Unknown", "white"))
    return render_template(
        "index.html",
        feature_names=feature_names,
        prediction=prediction,
        status_label=label,
        status_color=color
    )
if __name__ == "__main__":
    app.run(debug=True)

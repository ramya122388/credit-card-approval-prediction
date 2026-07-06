from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model and encoders
with open("models/model.pkl", "rb") as file:
    model = pickle.load(file)

with open("models/label_encoders.pkl", "rb") as file:
    label_encoders = pickle.load(file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    gender = request.form["gender"]
    own_car = request.form["own_car"]
    own_real_estate = request.form["own_real_estate"]
    annual_income = float(request.form["annual_income"])
    income_type = request.form["income_type"]
    education = request.form["education"]
    family_status = request.form["family_status"]
    housing_type = request.form["housing_type"]
    age = int(request.form["age"])
    years_employed = int(request.form["years_employed"])
    family_members = int(request.form["family_members"])
    emi_paid_off = int(request.form["emi_paid_off"])
    emi_past_dues = int(request.form["emi_past_dues"])
    number_of_loans = int(request.form["number_of_loans"])

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Own_Car": own_car,
        "Own_Real_Estate": own_real_estate,
        "Annual_Income": annual_income,
        "Income_Type": income_type,
        "Education": education,
        "Family_Status": family_status,
        "Housing_Type": housing_type,
        "Age": age,
        "Years_Employed": years_employed,
        "Family_Members": family_members,
        "EMI_Paid_Off": emi_paid_off,
        "EMI_Past_Dues": emi_past_dues,
        "Number_of_Loans": number_of_loans
    }])

    categorical_columns = [
        "Gender",
        "Own_Car",
        "Own_Real_Estate",
        "Income_Type",
        "Education",
        "Family_Status",
        "Housing_Type"
    ]

    for col in categorical_columns:
        input_data[col] = label_encoders[col].transform(input_data[col])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    classes = label_encoders["Approval_Status"].classes_

    result = classes[prediction]
    confidence = round(max(probability) * 100, 2)

    return render_template(
        "result.html",
        prediction=result,
        confidence=confidence,
        annual_income=annual_income,
        age=age,
        loans=number_of_loans,
        dues=emi_past_dues
    )


if __name__ == "__main__":
    app.run(debug=True)

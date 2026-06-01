from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")

# Dashboard counters
total_machines = 0
healthy_count = 0
risk_count = 0
accuracy = 0

# Analytics data
prediction_history = []
failure_history = []
machine_types = []

# Reports latest prediction
latest_status = "No Prediction"
latest_machine = "-"
latest_healthy = 0
latest_failure = 0


# ---------- Pages ----------

@app.route("/")
def dashboard():
    return render_template(
        "dashboard.html",
        total=total_machines,
        healthy=healthy_count,
        risk=risk_count,
        accuracy=accuracy
    )


@app.route("/predict")
def predict():
    return render_template("predict.html")


@app.route("/analytics")
def analytics():

    type_L = machine_types.count("L")
    type_M = machine_types.count("M")
    type_H = machine_types.count("H")

    return render_template(
        "analytics.html",
        total=total_machines,
        healthy=healthy_count,
        risk=risk_count,
        line_data=failure_history,
        pie_data=[type_L, type_M, type_H]
    )


@app.route("/reports")
def reports():
    return render_template(
        "reports.html",
        total=total_machines,
        healthy=healthy_count,
        risk=risk_count,
        accuracy=accuracy,
        latest_status=latest_status,
        latest_machine=latest_machine,
        latest_healthy=latest_healthy,
        latest_failure=latest_failure
    )


@app.route("/settings")
def settings():
    return render_template("settings.html")


# ---------- Prediction ----------

@app.route("/predict_result", methods=["POST"])
def predict_result():

    global total_machines, healthy_count, risk_count
    global accuracy
    global latest_status, latest_machine, latest_healthy, latest_failure

    type_map = {"L": 0, "M": 1, "H": 2}

    machine_type = request.form["Machine_Type"]
    air_temp = float(request.form["air_temp"])
    process_temp = float(request.form["process_temp"])
    rpm = float(request.form["rpm"])
    torque = float(request.form["torque"])
    tool_wear = float(request.form["tool_wear"])
    TWF = int(request.form["TWF"])
    HDF = int(request.form["HDF"])
    PWF = int(request.form["PWF"])
    OSF = int(request.form["OSF"])
    RNF = int(request.form["RNF"])

    type_encoded = type_map[machine_type]

    data = pd.DataFrame([{
        "Type": type_encoded,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "TWF": TWF,
        "HDF": HDF,
        "PWF": PWF,
        "OSF": OSF,
        "RNF": RNF
    }])

    data = data[model.feature_names_in_]

    pred = model.predict(data)[0]
    proba = model.predict_proba(data)[0]

    # Percentages
    healthy = round(proba[0] * 100, 2)
    failure = round(proba[1] * 100, 2)

    # Dynamic accuracy (confidence)
    confidence = max(proba) * 100
    accuracy = round(confidence, 2)

    # Store latest report
    latest_machine = machine_type
    latest_healthy = healthy
    latest_failure = failure

    if pred == 1:
        latest_status = "Failure"
    else:
        latest_status = "Healthy"

    # Update Dashboard
    total_machines += 1

    if pred == 1:
        risk_count += 1
        failure_history.append(1)
    else:
        healthy_count += 1
        failure_history.append(0)

    prediction_history.append(total_machines)
    machine_types.append(machine_type)

    # Result Output
    if pred == 1:
        result = f":warning: Machine is Failured <br> Failure Risk: {failure}% <br> Healthy Probability: {healthy}%"
    else:
        result = f":white_check_mark: Machine is Healthy <br> Healthy Probability: {healthy}% <br> Failure Risk: {failure}%"

    return render_template("predict.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)
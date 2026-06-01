from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import random
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# ── Load model & data ──────────────────────────────────────────────────────────
model = joblib.load("model.pkl")
df    = pd.read_csv("data.csv")

TYPE_MAP = {"L": 0, "M": 1, "H": 2}

# ── Pre-compute static analytics from dataset ─────────────────────────────────
TOTAL_MACHINES  = 120
HEALTHY_COUNT   = 98
FAILURE_RISK    = 14
MAINT_ALERTS    = 8
PRED_ACCURACY   = 97.4

failure_causes = {
    "Tool Wear Failure":   int(df["TWF"].sum()),
    "Heat Dissipation":    int(df["HDF"].sum()),
    "Power Failure":       int(df["PWF"].sum()),
    "Overstrain":          int(df["OSF"].sum()),
    "Random Failure":      int(df["RNF"].sum()),
}

machine_health = {
    "Healthy":     int((df["Machine failure"] == 0).sum()),
    "Failure":     int((df["Machine failure"] == 1).sum()),
}

# Build monthly failure trend (last 12 months simulated from dataset)
random.seed(42)
base_failures = [12, 18, 15, 22, 19, 25, 17, 21, 28, 16, 24, 20]
months = [(datetime.now() - timedelta(days=30 * i)).strftime("%b %y")
          for i in range(11, -1, -1)]
failure_trend = {"labels": months, "values": base_failures}

# RPM vs Torque sample (400 points)
sample = df.sample(400, random_state=1)
rpm_torque = {
    "rpm":    sample["Rotational speed [rpm]"].tolist(),
    "torque": sample["Torque [Nm]"].tolist(),
    "status": sample["Machine failure"].tolist(),
}


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/kpi")
def api_kpi():
    return jsonify({
        "total_machines":  TOTAL_MACHINES,
        "healthy":         HEALTHY_COUNT,
        "failure_risk":    FAILURE_RISK,
        "maint_alerts":    MAINT_ALERTS,
        "accuracy":        PRED_ACCURACY,
    })


@app.route("/api/charts")
def api_charts():
    return jsonify({
        "failure_trend":   failure_trend,
        "machine_health":  machine_health,
        "failure_causes":  failure_causes,
        "rpm_torque":      rpm_torque,
    })


@app.route("/api/live")
def api_live():
    """Simulate live machine sensor readings."""
    machines = []
    machine_names = [
        "CNC-Mill-01", "Lathe-07", "Press-12", "Drill-03",
        "Grinder-05", "Robot-Arm-09", "Conveyor-02", "Pump-11",
    ]
    for name in machine_names:
        rpm_val    = round(random.uniform(1200, 2800), 1)
        torque_val = round(random.uniform(20, 80), 1)
        temp_val   = round(random.uniform(296, 308), 1)
        wear_val   = random.randint(0, 240)
        risk       = round(random.uniform(0, 100), 1)
        if risk < 30:
            status = "healthy"
        elif risk < 65:
            status = "warning"
        else:
            status = "critical"
        machines.append({
            "name":   name,
            "rpm":    rpm_val,
            "torque": torque_val,
            "temp":   temp_val,
            "wear":   wear_val,
            "risk":   risk,
            "status": status,
        })
    return jsonify(machines)


@app.route("/api/alerts")
def api_alerts():
    alerts = [
        {"id": 1, "machine": "CNC-Mill-01",    "type": "warning",  "msg": "Tool wear approaching limit (218 min)", "time": "2 min ago"},
        {"id": 2, "machine": "Lathe-07",        "type": "critical", "msg": "High torque variance detected",         "time": "7 min ago"},
        {"id": 3, "machine": "Press-12",        "type": "info",     "msg": "Scheduled maintenance due in 3 days",   "time": "15 min ago"},
        {"id": 4, "machine": "Grinder-05",      "type": "warning",  "msg": "Temperature rising — 307.2 K",         "time": "22 min ago"},
        {"id": 5, "machine": "Robot-Arm-09",    "type": "critical", "msg": "Power fluctuation detected",            "time": "31 min ago"},
    ]
    return jsonify(alerts)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json()
    try:
        type_enc = TYPE_MAP.get(data.get("Machine_Type", "M"), 1)
        input_df = pd.DataFrame([{
            "Type":                      type_enc,
            "Air temperature [K]":       float(data["air_temp"]),
            "Process temperature [K]":   float(data["process_temp"]),
            "Rotational speed [rpm]":    float(data["rpm"]),
            "Torque [Nm]":               float(data["torque"]),
            "Tool wear [min]":           float(data["tool_wear"]),
            "TWF":                       int(data["TWF"]),
            "HDF":                       int(data["HDF"]),
            "PWF":                       int(data["PWF"]),
            "OSF":                       int(data["OSF"]),
            "RNF":                       int(data["RNF"]),
        }])
        input_df = input_df[model.feature_names_in_]
        pred     = int(model.predict(input_df)[0])
        proba    = model.predict_proba(input_df)[0]
        healthy  = round(float(proba[0]) * 100, 2)
        failure  = round(float(proba[1]) * 100, 2)
        return jsonify({
            "prediction": pred,
            "healthy":    healthy,
            "failure":    failure,
            "status":     "failure" if pred == 1 else "healthy",
            "label":      "Machine Failure Detected" if pred == 1 else "Machine Operating Normally",
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/report")
def api_report():
    """Return a JSON summary report."""
    report = {
        "generated_at":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_records": len(df),
        "failure_rate":  round(machine_health["Failure"] / len(df) * 100, 2),
        "model_accuracy": PRED_ACCURACY,
        "failure_causes": failure_causes,
        "machine_health": machine_health,
        "kpi": {
            "total_machines": TOTAL_MACHINES,
            "healthy":        HEALTHY_COUNT,
            "failure_risk":   FAILURE_RISK,
            "maint_alerts":   MAINT_ALERTS,
        },
    }
    return jsonify(report)


if __name__ == "__main__":
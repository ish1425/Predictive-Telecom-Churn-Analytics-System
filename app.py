import gradio as gr
import joblib
import matplotlib.pyplot as plt
import pandas as pd


model = joblib.load("churn_model.pkl")

APP_CSS = """
.result-panel {
    border: 1px solid #d9e2ec;
    border-radius: 8px;
    padding: 18px;
    background: #ffffff;
}
.risk-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
}
.risk-badge {
    border-radius: 999px;
    color: #ffffff;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 7px 12px;
}
.risk-high {
    background: #b42318;
}
.risk-medium {
    background: #b54708;
}
.risk-low {
    background: #027a48;
}
.probability {
    color: #111827;
    font-size: 28px;
    font-weight: 700;
}
.panel-label {
    color: #667085;
    font-size: 13px;
    font-weight: 600;
    margin: 0 0 6px;
    text-transform: uppercase;
}
.recommendation-grid {
    display: grid;
    gap: 10px;
    margin-top: 14px;
}
.recommendation-card {
    border-left: 4px solid #2563eb;
    border-radius: 6px;
    background: #f8fafc;
    color: #1f2937;
    font-size: 15px;
    line-height: 1.4;
    padding: 12px 14px;
}
"""

FEATURE_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "PaymentMethod",
    "InternetService",
]


def build_recommendations(churn_prob, tenure, monthly, contract, payment):
    recommendations = []

    if contract == "Month-to-month":
        recommendations.append("Offer a yearly contract incentive")

    if monthly >= 80:
        recommendations.append("Offer a pricing discount or customized bundle")

    if payment == "Electronic check":
        recommendations.append("Suggest switching to automatic payment")

    if tenure <= 12:
        recommendations.append("Schedule onboarding or support follow-up")

    if not recommendations:
        if churn_prob >= 0.70:
            recommendations.append("Offer discount / retention plan")
        elif churn_prob >= 0.40:
            recommendations.append("Send engagement offer")
        else:
            recommendations.append("Customer likely to stay")

    return recommendations


def format_result_panel(risk, percent, recommendations):
    risk_class = {
        "HIGH RISK": "risk-high",
        "MEDIUM RISK": "risk-medium",
        "LOW RISK": "risk-low",
    }[risk]
    recommendation_cards = "".join(
        f'<div class="recommendation-card">{item}</div>' for item in recommendations
    )

    return f"""
<div class="result-panel">
    <div class="risk-header">
        <div>
            <p class="panel-label">Prediction Result</p>
            <div class="risk-badge {risk_class}">{risk}</div>
        </div>
        <div>
            <p class="panel-label">Churn Probability</p>
            <div class="probability">{percent:.3f}%</div>
        </div>
    </div>
    <p class="panel-label">Recommended Actions</p>
    <div class="recommendation-grid">
        {recommendation_cards}
    </div>
</div>
"""


def predict_churn(senior, tenure, monthly, total, contract, payment, internet):
    data = pd.DataFrame(
        [[senior, tenure, monthly, total, contract, payment, internet]],
        columns=FEATURE_COLUMNS,
    )

    churn_prob = model.predict_proba(data)[0][1]
    percent = churn_prob * 100

    if churn_prob >= 0.70:
        risk = "HIGH RISK"
    elif churn_prob >= 0.40:
        risk = "MEDIUM RISK"
    else:
        risk = "LOW RISK"

    recommendations = build_recommendations(churn_prob, tenure, monthly, contract, payment)

    fig, ax = plt.subplots()
    ax.bar(["Stay", "Churn"], [1 - churn_prob, churn_prob])
    ax.set_ylim(0, 1)
    ax.set_title("Churn Probability Distribution")
    ax.set_ylabel("Probability")

    return format_result_panel(risk, percent, recommendations), fig


def preset_loyal():
    return 0, 60, 20, 1200, "Two year", "Credit card (automatic)", "DSL"


def preset_average():
    return 0, 24, 70, 1500, "Month-to-month", "Electronic check", "Fiber optic"


def preset_high_risk():
    return 1, 5, 95, 200, "Month-to-month", "Electronic check", "Fiber optic"


with gr.Blocks(css=APP_CSS) as demo:
    gr.Markdown("# Telecom Churn Prediction Dashboard")
    gr.Markdown("Predict customer churn risk using AI + interactive controls")

    with gr.Row():
        with gr.Column():
            senior = gr.Number(label="Senior Citizen (0/1)", value=0)
            tenure = gr.Number(label="Tenure (months)", value=24)
            monthly = gr.Number(label="Monthly Charges", value=70)
            total = gr.Number(label="Total Charges", value=1500)

            contract = gr.Radio(
                ["Month-to-month", "One year", "Two year"],
                label="Contract Type",
                value="Month-to-month",
            )

            payment = gr.Radio(
                [
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                    "Electronic check",
                    "Mailed check",
                ],
                label="Payment Method",
                value="Electronic check",
            )

            internet = gr.Radio(
                ["DSL", "Fiber optic", "No"],
                label="Internet Service",
                value="Fiber optic",
            )

            predict_btn = gr.Button("Predict Churn")

            gr.Markdown("### Quick Scenarios")
            btn1 = gr.Button("Loyal Customer")
            btn2 = gr.Button("Average Customer")
            btn3 = gr.Button("High Risk Customer")

        with gr.Column():
            output_text = gr.HTML(label="Prediction Result")
            chart = gr.Plot(label="Probability Chart")

    predict_btn.click(
        predict_churn,
        inputs=[senior, tenure, monthly, total, contract, payment, internet],
        outputs=[output_text, chart],
    )

    btn1.click(preset_loyal, outputs=[senior, tenure, monthly, total, contract, payment, internet])
    btn2.click(preset_average, outputs=[senior, tenure, monthly, total, contract, payment, internet])
    btn3.click(preset_high_risk, outputs=[senior, tenure, monthly, total, contract, payment, internet])


demo.launch()

import gradio as gr
import joblib
import matplotlib.pyplot as plt
import pandas as pd


model = joblib.load("churn_model.pkl")

FEATURE_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "PaymentMethod",
    "InternetService",
]


def predict_churn(senior, tenure, monthly, total, contract, payment, internet):
    data = pd.DataFrame(
        [[senior, tenure, monthly, total, contract, payment, internet]],
        columns=FEATURE_COLUMNS,
    )

    churn_prob = model.predict_proba(data)[0][1]
    percent = churn_prob * 100

    if churn_prob >= 0.70:
        risk = "HIGH RISK"
        rec = "Offer discount / retention plan"
    elif churn_prob >= 0.40:
        risk = "MEDIUM RISK"
        rec = "Send engagement offer"
    else:
        risk = "LOW RISK"
        rec = "Customer likely to stay"

    fig, ax = plt.subplots()
    ax.bar(["Stay", "Churn"], [1 - churn_prob, churn_prob])
    ax.set_ylim(0, 1)
    ax.set_title("Churn Probability Distribution")
    ax.set_ylabel("Probability")

    return f"""
{risk}

Churn Probability: {percent:.3f}%

Recommendation: {rec}
""", fig


def preset_loyal():
    return 0, 60, 20, 1200, "Two year", "Credit card (automatic)", "DSL"


def preset_average():
    return 0, 24, 70, 1500, "Month-to-month", "Electronic check", "Fiber optic"


def preset_high_risk():
    return 1, 5, 95, 200, "Month-to-month", "Electronic check", "Fiber optic"


with gr.Blocks() as demo:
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
            output_text = gr.Textbox(label="Prediction Result")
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

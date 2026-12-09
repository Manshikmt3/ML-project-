
import gradio as gr
import joblib
import pandas as pd
import plotly.express as px

# Load saved model and dashboard information
data = joblib.load("delivery_dashboard/delivery_model.pkl")

model = data["model"]
features = data["feature_columns"]
categories = data["category_options"]
defaults = data["default_values"]

mae = data["mae"]
rmse = data["rmse"]
r2 = data["r2"]

importance_df = data["feature_importance"]


# Prediction function
def predict_delivery(
    age, ratings, distance, weather, traffic,
    vehicle_condition, order_type, vehicle_type,
    multiple_deliveries, festival, city, order_hour
):

    input_data = {
        "Delivery_person_Age": age,
        "Delivery_person_Ratings": ratings,
        "Distance_km": distance,
        "Weather_conditions": weather,
        "Road_traffic_density": traffic,
        "Vehicle_condition": vehicle_condition,
        "Type_of_order": order_type,
        "Type_of_vehicle": vehicle_type,
        "multiple_deliveries": multiple_deliveries,
        "Festival": festival,
        "City": city,
        "Order_hour": order_hour
    }

    input_df = pd.DataFrame([input_data], columns=features)

    prediction = float(model.predict(input_df)[0])
    prediction = max(0, prediction)

    return f"{prediction:.1f} minutes"


# Feature importance chart
importance_chart = px.bar(
    importance_df.head(15).sort_values("Importance"),
    x="Importance",
    y="Feature",
    orientation="h",
    title="Top 15 Important Features",
    labels={
        "Importance": "Importance Score",
        "Feature": "Model Feature"
    }
)


# Main dashboard
with gr.Blocks(title="Food Delivery Time Prediction") as app:

    gr.Markdown("""
    # 🍔 Food Delivery Time Prediction
    ### Machine Learning Powered Delivery Intelligence

    Predict food delivery time using a trained Random Forest model.
    """)

    with gr.Tabs():

        # OVERVIEW
        with gr.Tab("Overview"):

            gr.Markdown(f"""
            ## Project Overview

            This application predicts food delivery time using
            12 delivery-related input features.

            | Model Metric | Result |
            |---|---:|
            | Algorithm | Random Forest |
            | Input Features | {len(features)} |
            | MAE | {mae:.2f} minutes |
            | RMSE | {rmse:.2f} minutes |
            | R² Score | {r2:.2f} |
            """)

        # PREDICTION
        with gr.Tab("Delivery Prediction"):

            gr.Markdown("## Enter Delivery Information")

            with gr.Row():

                with gr.Column():

                    age = gr.Slider(
                        18, 50,
                        value=defaults["Delivery_person_Age"],
                        step=1,
                        label="Delivery Person Age"
                    )

                    ratings = gr.Slider(
                        1, 5,
                        value=defaults["Delivery_person_Ratings"],
                        step=0.1,
                        label="Delivery Person Rating"
                    )

                    distance = gr.Slider(
                        0.1, 30,
                        value=defaults["Distance_km"],
                        step=0.1,
                        label="Delivery Distance (km)"
                    )

                    weather = gr.Dropdown(
                        choices=categories["Weather_conditions"],
                        value=defaults["Weather_conditions"],
                        label="Weather Conditions"
                    )

                    traffic = gr.Dropdown(
                        choices=categories["Road_traffic_density"],
                        value=defaults["Road_traffic_density"],
                        label="Road Traffic Density"
                    )

                    vehicle_condition = gr.Slider(
                        0, 3,
                        value=defaults["Vehicle_condition"],
                        step=1,
                        label="Vehicle Condition"
                    )

                with gr.Column():

                    order_type = gr.Dropdown(
                        choices=categories["Type_of_order"],
                        value=defaults["Type_of_order"],
                        label="Type of Order"
                    )

                    vehicle_type = gr.Dropdown(
                        choices=categories["Type_of_vehicle"],
                        value=defaults["Type_of_vehicle"],
                        label="Vehicle Type"
                    )

                    multiple_deliveries = gr.Slider(
                        0, 3,
                        value=defaults["multiple_deliveries"],
                        step=1,
                        label="Multiple Deliveries"
                    )

                    festival = gr.Dropdown(
                        choices=categories["Festival"],
                        value=defaults["Festival"],
                        label="Festival"
                    )

                    city = gr.Dropdown(
                        choices=categories["City"],
                        value=defaults["City"],
                        label="City"
                    )

                    order_hour = gr.Slider(
                        0, 23,
                        value=defaults["Order_hour"],
                        step=1,
                        label="Order Hour"
                    )

            predict_button = gr.Button(
                "Predict Delivery Time",
                variant="primary"
            )

            prediction_output = gr.Textbox(
                label="Estimated Delivery Time",
                interactive=False
            )

            predict_button.click(
                fn=predict_delivery,
                inputs=[
                    age, ratings, distance, weather, traffic,
                    vehicle_condition, order_type, vehicle_type,
                    multiple_deliveries, festival, city, order_hour
                ],
                outputs=prediction_output
            )

        # MODEL PERFORMANCE
        with gr.Tab("Model Performance"):

            gr.Markdown("## Random Forest Evaluation")

            gr.Markdown(f"""
            - **MAE:** {mae:.2f} minutes
            - **RMSE:** {rmse:.2f} minutes
            - **R² Score:** {r2:.2f}
            """)

            gr.Markdown("""
            Lower MAE and RMSE indicate smaller prediction errors.
            Higher R² indicates better explanatory performance.
            """)

        # FEATURE IMPORTANCE
        with gr.Tab("Feature Importance"):

            gr.Markdown("## Important Prediction Factors")

            gr.Plot(value=importance_chart)

            gr.Dataframe(
                value=importance_df.head(15),
                label="Feature Importance Table"
            )


# Launch dashboard
if __name__ == "__main__":
    app.launch(
        share=True,
        theme=gr.themes.Soft()
    )

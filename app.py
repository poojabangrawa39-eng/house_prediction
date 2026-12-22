from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

df = pd.read_csv("housing.csv")

model = pickle.load(open("model.pkl", "rb"))

le_property_type = pickle.load(open("le_property_type.pkl", "rb"))
le_location_area = pickle.load(open("le_location_area.pkl", "rb"))
le_furnished = pickle.load(open("le_furnished.pkl", "rb"))

property_types = sorted(df["property_type"].unique())
locations = sorted(df["location_area"].unique())
furnished_list = sorted(df["furnished_status"].unique())


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    pname = None
    desc = None

    if request.method == "POST":
        property_type = request.form["property_type"]
        location_area = request.form["location_area"]
        area = float(request.form["area"])

        if property_type == "Plot":
            bhk = 0
            bath = 0
            furnished_status = "Unfurnished"
        else:
            bhk = int(request.form.get("bhk", 0))
            bath = int(request.form.get("bath", 0))
            furnished_status = request.form.get("furnished_status", "Unfurnished")

        ptype = le_property_type.transform([property_type])[0]
        loc = le_location_area.transform([location_area])[0]
        furnish = le_furnished.transform([furnished_status])[0]

        features = np.array([[ptype, loc, area, bhk, bath, furnish]])
        predicted_price = model.predict(features)[0]

        prediction = f"{predicted_price:,.0f}"

        filtered = df[
            (df["property_type"] == property_type) &
            (df["location_area"] == location_area)
        ]

        if property_type != "Plot":
            filtered = filtered[filtered["bhk"] == bhk]

        if not filtered.empty:
            row = filtered.iloc[0]
            pname = row["property"]
            desc = row["property_description"]
        else:
            pname = "Custom Property"
            desc = "Based on your inputs, this property has been predicted using your selected details."

    return render_template(
        "index.html",
        property_types=property_types,
        locations=locations,
        furnished_list=furnished_list,
        prediction=prediction,
        pname=pname,
        desc=desc
    )


if __name__ == "__main__":
    app.run(debug=True)
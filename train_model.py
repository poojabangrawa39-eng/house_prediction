import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv("housing.csv")

# Features
features = [
    "property_type",
    "location_area",
    "area(sq-ft)",
    "bhk",
    "bath",
    "furnished_status"
]

target = "total_price"

# Copy data
data = df.copy()

# Label encoders
le_property_type = LabelEncoder()
le_location_area = LabelEncoder()
le_furnished = LabelEncoder()

# Encode categorical columns
data["property_type"] = le_property_type.fit_transform(data["property_type"])
data["location_area"] = le_location_area.fit_transform(data["location_area"])
data["furnished_status"] = le_furnished.fit_transform(data["furnished_status"])

# Training data
X = data[features]
y = data[target]

# Train model
model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

# Save encoders
pickle.dump(le_property_type, open("le_property_type.pkl", "wb"))
pickle.dump(le_location_area, open("le_location_area.pkl", "wb"))
pickle.dump(le_furnished, open("le_furnished.pkl", "wb"))

print("Model trained successfully!")
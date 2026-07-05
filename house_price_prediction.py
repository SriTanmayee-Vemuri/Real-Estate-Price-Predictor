import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Function to clean total_sqft
def convert_sqft(x):
    tokens = str(x).split('-')

    if len(tokens) == 2:
        return (float(tokens[0]) + float(tokens[1])) / 2

    try:
        return float(x)
    except:
        return None

# Load dataset
df = pd.read_csv('bengaluru_house_prices.csv')

# Select required columns
df = df[['location', 'size', 'total_sqft', 'bath', 'price']]

# Remove missing values
df.dropna(inplace=True)

# Convert size column (e.g., "2 BHK" -> 2)
df['size'] = df['size'].str.extract('(\d+)')
df['size'] = pd.to_numeric(df['size'])

# Clean total_sqft column
df['total_sqft'] = df['total_sqft'].apply(convert_sqft)

# Remove invalid rows
df.dropna(inplace=True)

# Encode location
le = LabelEncoder()
df['location'] = le.fit_transform(df['location'])

# Features and target
X = df[['location', 'size', 'total_sqft', 'bath']]
y = df['price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions on test data
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Dataset Shape:", df.shape)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# -----------------------------
# Predict Price for New House
# -----------------------------
location = input("Enter location: ")
size = int(input("Enter number of bedrooms: "))
sqft = float(input("Enter total sqft: "))
bath = int(input("Enter number of bathrooms: "))

try:
    location_encoded = le.transform([location])[0]

    new_house = pd.DataFrame({
        'location': [location_encoded],
        'size': [size],
        'total_sqft': [sqft],
        'bath': [bath]
    })

    price = model.predict(new_house)

    print("Predicted House Price:", round(price[0], 2), "Lakhs")

except ValueError:
    print("Location not found in dataset. Please enter a valid location.")

# -----------------------------
# Visualization
# -----------------------------
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.5)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color='red',
    linewidth=2,
    label='Perfect Prediction'
)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.legend()

plt.show()
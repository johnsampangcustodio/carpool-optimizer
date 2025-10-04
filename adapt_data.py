import pandas as pd
import numpy as np
import json
import os

# --- Configuration ---
RAW_CSV_PATH = 'data/rideshare_kaggle.csv'
ADAPTED_CSV_PATH = 'data/rideshare_adapted.csv'
SAMPLE_SIZE = 500
# ---------------------

print(f"Reading raw data from '{RAW_CSV_PATH}'...")
try:
    df = pd.read_csv(RAW_CSV_PATH)
except FileNotFoundError:
    print(f"Error: Raw data file not found at '{RAW_CSV_PATH}'. Make sure it's in the 'data' directory.")
    exit()

print("Adapting data to project specifications...")

# 1. Rename the columns that DO exist
df.rename(columns={
    'id': 'user_id',
    'latitude': 'start_lat',
    'longitude': 'start_long',
    'datetime': 'pickup_time'
}, inplace=True)

# 2. Engineer the missing destination coordinates
print("Engineering missing destination coordinates...")
# Create a random offset to simulate a city trip (approx. 2-10 km)
lat_offset = np.random.uniform(-0.02, 0.02, size=len(df)) + np.random.choice([-0.05, 0.05], size=len(df))
long_offset = np.random.uniform(-0.02, 0.02, size=len(df)) + np.random.choice([-0.05, 0.05], size=len(df))
df['end_lat'] = df['start_lat'] + lat_offset
df['end_long'] = df['start_long'] + long_offset

# 3. Generate other missing columns ('seats_available' and 'preferences')
print("Generating mock seats and preferences...")
is_driver = np.random.rand(len(df)) < 0.2
df['seats_available'] = np.where(is_driver, np.random.randint(1, 5, len(df)), 0)

def create_mock_prefs(row):
    prefs = {
        "gender": np.random.choice(["any", "male", "female"], p=[0.6, 0.2, 0.2]),
        "smoking": np.random.choice(["no", "yes"], p=[0.8, 0.2]),
        "music": np.random.choice(["pop", "rock", "quiet", "any"]),
    }
    return json.dumps(prefs)

df['preferences'] = df.apply(create_mock_prefs, axis=1)

# 4. Finalize the dataset
final_cols = [
    'user_id', 'start_lat', 'start_long', 'end_lat', 'end_long',
    'pickup_time', 'seats_available', 'preferences'
]

# Drop any rows that might have issues and select final columns
df.dropna(subset=['start_lat', 'start_long', 'end_lat', 'end_long'], inplace=True)
df_adapted = df[final_cols].copy()

# 5. Sample the data down to a manageable size
print(f"Original size: {len(df_adapted)} users. Sampling down to {SAMPLE_SIZE} for performance.")
df_adapted = df_adapted.sample(n=SAMPLE_SIZE, random_state=42)

# 6. Save the new, compliant file
os.makedirs('data', exist_ok=True)
df_adapted.to_csv(ADAPTED_CSV_PATH, index=False)
print(f"\nSuccess! A {SAMPLE_SIZE}-user sample saved to '{ADAPTED_CSV_PATH}'.")
print("You can now run the main program using this new file.")
import pandas as pd
import numpy as np
import json
import os
from sklearn.preprocessing import MinMaxScaler

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the distance between two points on Earth in kilometers
    using the Haversine formula.
    """
    R = 6371  # Earth radius in kilometers
    
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    
    a = np.sin(dlat / 2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    
    distance = R * c
    return distance

def load_and_preprocess_data(file_path: str) -> pd.DataFrame:
    """
    Loads user data from a CSV, validates it, and engineers features for matching.

    Args:
        file_path (str): Path to the input CSV file.

    Returns:
        pd.DataFrame: A DataFrame with processed data and engineered features, 
                      or None if the file is invalid.
    """
    print(f"Loading and preprocessing data from {file_path}...")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return None

    # 1. Validation: Check for essential columns and drop rows with null coordinates
    required_cols = ['start_lat', 'start_long', 'end_lat', 'end_long', 'preferences']
    df.dropna(subset=required_cols, inplace=True)
    
    # 2. Type Conversion & Parsing
    # Convert pickup_time to datetime objects
    df['pickup_time'] = pd.to_datetime(df['pickup_time'], errors='coerce')
    df.dropna(subset=['pickup_time'], inplace=True)

    # Parse JSON preferences string into a dictionary
    def parse_prefs(prefs_str):
        try:
            return json.loads(prefs_str.replace("'", "\"")) # Handle single quotes
        except (json.JSONDecodeError, AttributeError):
            return {}
    
    df['preferences_dict'] = df['preferences'].apply(parse_prefs)
    
    # 3. Feature Engineering: One-Hot Encode Preferences
    # Expand the dictionary into a DataFrame
    prefs_df = pd.json_normalize(df['preferences_dict'])
    # One-hot encode the categorical preferences
    prefs_encoded = pd.get_dummies(prefs_df, columns=prefs_df.columns).astype(int)
    
    # Combine original data with encoded preferences
    df = pd.concat([df, prefs_encoded], axis=1)

    # 4. Feature Scaling: Normalize Coordinates for Clustering
    scaler = MinMaxScaler()
    coords = ['start_lat', 'start_long', 'end_lat', 'end_long']
    df[[f'{c}_norm' for c in coords]] = scaler.fit_transform(df[coords])

    # Clean up intermediate columns
    df.drop(columns=['preferences', 'preferences_dict'], inplace=True)
    
    print(f"Preprocessing complete. Loaded {len(df)} valid user records.")
    return df

def generate_synthetic_data(num_users=100, output_path="data/sample_data.csv"):
    """
    Generates a synthetic dataset of carpool users (drivers and passengers).
    (Retained for fallback and testing purposes as per spec).
    """
    # (The code for this function remains the same as in the previous step)
    print(f"Generating {num_users} synthetic users...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    data = []
    lat_min, lat_max = 47.4, 47.8
    long_min, long_max = -122.5, -122.1

    for i in range(num_users):
        is_driver = np.random.rand() < 0.2
        user_prefs = {
            "gender": np.random.choice(["any", "male", "female"], p=[0.6, 0.2, 0.2]),
            "smoking": np.random.choice(["no", "yes"], p=[0.8, 0.2]),
            "music": np.random.choice(["pop", "rock", "quiet", "any"], p=[0.3, 0.3, 0.3, 0.1])
        }
        base_time = pd.Timestamp.now().floor('h')
        pickup_time = base_time + pd.Timedelta(minutes=np.random.randint(0, 120))
        user_data = {
            "user_id": f"user_{i+1}",
            "start_lat": np.random.uniform(lat_min, lat_max),
            "start_long": np.random.uniform(long_min, long_max),
            "end_lat": np.random.uniform(lat_min, lat_max),
            "end_long": np.random.uniform(long_min, long_max),
            "preferences": json.dumps(user_prefs),
            "pickup_time": pickup_time.strftime("%Y-%m-%d %H:%M:%S"),
            "seats_available": np.random.randint(1, 5) if is_driver else 0
        }
        data.append(user_data)

    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Synthetic data saved to {output_path}")
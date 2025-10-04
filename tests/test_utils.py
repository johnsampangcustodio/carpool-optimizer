import pandas as pd
from utils import load_and_preprocess_data, haversine_distance
import pytest
import os

def test_haversine_distance():
    """Test distance between two known points (e.g., Seattle to Bellevue)."""
    # Coords for Seattle and Bellevue, WA
    seattle_lat, seattle_lon = 47.6062, -122.3321
    bellevue_lat, bellevue_lon = 47.6101, -122.2015
    distance = haversine_distance(seattle_lat, seattle_lon, bellevue_lat, bellevue_lon)
    # Distance is approx 10-11 km
    assert 10 < distance < 11

def test_data_loading_with_errors():
    """Test that preprocessing handles malformed data gracefully."""
    # Create a temporary bad CSV
    bad_data = {
        'user_id': ['user_1', 'user_2', 'user_3'],
        'start_lat': [47.6, None, 47.5], # Null coordinate
        'start_long': [-122.3, -122.4, -122.2],
        'end_lat': [47.7, 47.8, 47.9],
        'end_long': [-122.1, -122.0, -122.1],
        'preferences': ['{"smoking": "no"}', 'bad-json', '{"smoking": "yes"}'], # Malformed JSON
        'pickup_time': ['2025-10-03 15:00:00', '2025-10-03 16:00:00', '2025-10-03 17:00:00'],
        'seats_available': [0, 1, 0]
    }
    df_bad = pd.DataFrame(bad_data)
    bad_csv_path = 'tests/bad_data.csv'
    df_bad.to_csv(bad_csv_path, index=False)
    
    # The function should drop the 2 invalid rows and load 1 valid row
    processed_df = load_and_preprocess_data(bad_csv_path)
    assert len(processed_df) == 1
    assert processed_df.iloc[0]['user_id'] == 'user_3'
    
    os.remove(bad_csv_path) # Clean up
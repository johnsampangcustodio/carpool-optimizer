import pandas as pd
import networkx as nx
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from utils import haversine_distance

def find_matches(df: pd.DataFrame, num_clusters: int = 15) -> pd.DataFrame:
    """
    Main function to find carpool matches.
    Orchestrates clustering, graph building, matching, and formatting.

    Args:
        df (pd.DataFrame): The preprocessed user data.
        num_clusters (int): The number of geographic clusters to create.

    Returns:
        pd.DataFrame: A dataframe containing the matched carpool groups.
    """
    print("Starting the matching process...")
    
    # 1. Separate drivers and passengers
    drivers = df[df['seats_available'] > 0].copy()
    passengers = df[df['seats_available'] == 0].copy()
    
    if drivers.empty or passengers.empty:
        print("Not enough drivers or passengers to create matches.")
        return pd.DataFrame()

    # 2. Cluster users to reduce search space
    df['cluster'] = _cluster_users(df, num_clusters)
    
    # 3. Build the compatibility graph
    G = _build_match_graph(df)
    
    # 4. Perform matching and create groups
    groups = _create_groups_from_matches(G, df)

    # 5. Format results into a clean DataFrame
    results_df = _format_output(groups, df)
    
    print(f"Matching process complete. Found {len(results_df)} carpool groups.")
    return results_df, G

def _cluster_users(df: pd.DataFrame, num_clusters: int) -> np.ndarray:
    """Applies KMeans clustering based on normalized start coordinates."""
    coords = df[['start_lat_norm', 'start_long_norm']].values
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init='auto')
    return kmeans.fit_predict(coords)

def _build_match_graph(df: pd.DataFrame) -> nx.Graph:
    """
    Builds a weighted graph where edges represent feasible driver-passenger matches.
    """
    G = nx.Graph()
    
    # Identify columns that represent one-hot encoded preferences
    pref_cols = [col for col in df.columns if any(p in col for p in ['gender_', 'smoking_', 'music_'])]

    # Iterate through each cluster to find potential matches
    for cluster_id in df['cluster'].unique():
        cluster_df = df[df['cluster'] == cluster_id]
        
        drivers = cluster_df[cluster_df['seats_available'] > 0]
        passengers = cluster_df[cluster_df['seats_available'] == 0]

        # Compare every driver with every passenger in the cluster
        for _, driver in drivers.iterrows():
            for _, passenger in passengers.iterrows():
                # Feasibility Check 1: Proximity
                start_dist = haversine_distance(driver['start_lat'], driver['start_long'], passenger['start_lat'], passenger['start_long'])
                end_dist = haversine_distance(driver['end_lat'], driver['end_long'], passenger['end_lat'], passenger['end_long'])

                if start_dist > 5.0 or end_dist > 3.0:  # Max 5km start, 3km end distance
                    continue

                # Feasibility Check 2: Preference Compatibility
                driver_prefs = driver[pref_cols].values.reshape(1, -1)
                passenger_prefs = passenger[pref_cols].values.reshape(1, -1)
                pref_similarity = cosine_similarity(driver_prefs, passenger_prefs)[0][0]
                
                if pref_similarity < 0.7:
                    continue
                
                # If feasible, calculate composite edge weight (higher is better)
                # We invert distance so that smaller distances get higher scores.
                distance_score = 1 - (start_dist / 5.0) # Normalized score
                time_score = distance_score # Mocking time as proportional to distance
                
                # Composite weight based on spec
                weight = (0.4 * distance_score) + \
                         (0.3 * time_score) + \
                         (0.2 * pref_similarity) + \
                         (0.1 * distance_score) # CO2 is also a function of distance

                G.add_edge(driver['user_id'], passenger['user_id'], weight=weight)
    return G

def _create_groups_from_matches(G: nx.Graph, df: pd.DataFrame) -> dict:
    """
    Applies max weight matching and assembles pairs into capacity-aware groups.
    """
    # Find the best pairwise matches in the entire graph
    matches = nx.max_weight_matching(G, maxcardinality=True)
    
    user_to_group = {} # Track which user is in which group
    groups = {} # Key: driver_id, Value: list of passenger_ids

    # Assemble pairs into groups, respecting driver capacity
    for u, v in matches:
        # Identify who is the driver and who is the passenger
        u_is_driver = df.loc[df['user_id'] == u, 'seats_available'].iloc[0] > 0
        v_is_driver = df.loc[df['user_id'] == v, 'seats_available'].iloc[0] > 0
        
        if u_is_driver and not v_is_driver:
            driver_id, passenger_id = u, v
        elif not u_is_driver and v_is_driver:
            driver_id, passenger_id = v, u
        else:
            continue # Skip driver-driver or passenger-passenger matches

        # Check if driver or passenger is already matched
        if driver_id in user_to_group or passenger_id in user_to_group:
            continue
            
        # Add driver to a new group if they don't have one yet
        if driver_id not in groups:
            groups[driver_id] = []

        # Check driver capacity
        driver_capacity = df.loc[df['user_id'] == driver_id, 'seats_available'].iloc[0]
        if len(groups[driver_id]) < driver_capacity:
            groups[driver_id].append(passenger_id)
            user_to_group[passenger_id] = driver_id # Mark passenger as grouped
            user_to_group[driver_id] = driver_id   # Mark driver as grouped
            
    return groups

def _format_output(groups: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Formats the matched groups into a structured DataFrame for output."""
    output_data = []
    group_id_counter = 1
    
    for driver_id, passenger_ids in groups.items():
        if not passenger_ids: continue # Skip drivers who matched with no one

        driver_info = df[df['user_id'] == driver_id].iloc[0]
        
        # Calculate CO2 saved: (passengers * driver_route_dist * CO2_per_km)
        driver_route_dist = haversine_distance(driver_info['start_lat'], driver_info['start_long'], driver_info['end_lat'], driver_info['end_long'])
        co2_saved = len(passenger_ids) * driver_route_dist * 0.12 # 0.12 kg/km

        group_data = {
            'group_id': f"group_{group_id_counter}",
            'user_ids': [driver_id] + passenger_ids,
            'driver_id': driver_id,
            'passenger_count': len(passenger_ids),
            'route_start_lat': driver_info['start_lat'],
            'route_start_long': driver_info['start_long'],
            'route_end_lat': driver_info['end_lat'],
            'route_end_long': driver_info['end_long'],
            'cost_savings_pct': round(np.random.uniform(25, 50), 2), # Mock savings as per spec
            'co2_saved_kg': round(co2_saved, 2)
        }
        output_data.append(group_data)
        group_id_counter += 1
        
    return pd.DataFrame(output_data)
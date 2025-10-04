import os
import pandas as pd
import folium
import matplotlib.pyplot as plt
import networkx as nx

def generate_all_visualizations(results_df: pd.DataFrame, user_df: pd.DataFrame, G: nx.Graph, output_dir: str = "results/plots"):
    """
    Generates and saves all visualizations as specified.

    Args:
        results_df (pd.DataFrame): The DataFrame of matched carpool groups.
        user_df (pd.DataFrame): The preprocessed DataFrame of all users.
        G (nx.Graph): The compatibility graph from the matching process.
        output_dir (str): The directory to save the plot files.
    """
    print("Generating visualizations...")
    os.makedirs(output_dir, exist_ok=True)

    # Generate visualizations for the matched groups
    if not results_df.empty:
        create_folium_map(results_df, os.path.join(output_dir, "routes_map.html"))
        plot_cost_savings(results_df, os.path.join(output_dir, "cost_savings.png"))

    # Generate visualizations for the input user data
    if not user_df.empty:
        plot_user_density_heatmap(user_df, os.path.join(output_dir, "user_density_heatmap.png"))
        plot_preference_distribution(user_df, os.path.join(output_dir, "preference_distribution.png"))

    # Generate graph visualization (with logic for large graphs)
    if G.number_of_nodes() > 0:
        plot_match_graph(G, os.path.join(output_dir, "match_graph.png"))

    print(f"Visualizations saved to '{output_dir}'")

def create_folium_map(results_df: pd.DataFrame, output_path: str):
    """Generates an interactive HTML map of the matched carpool routes."""
    if results_df.empty: return
    
    map_center = [results_df['route_start_lat'].mean(), results_df['route_start_long'].mean()]
    m = folium.Map(location=map_center, zoom_start=12, tiles="cartodbpositron")

    for _, group in results_df.iterrows():
        folium.Marker(
            location=[group['route_start_lat'], group['route_start_long']],
            popup=f"<b>{group['group_id']} Start</b><br>Driver: {group['driver_id']}",
            icon=folium.Icon(color='green', icon='play')
        ).add_to(m)
        
        folium.Marker(
            location=[group['route_end_lat'], group['route_end_long']],
            popup=f"<b>{group['group_id']} End</b>",
            icon=folium.Icon(color='red', icon='stop')
        ).add_to(m)

        folium.PolyLine(
            locations=[(group['route_start_lat'], group['route_start_long']), (group['route_end_lat'], group['route_end_long'])],
            color='blue', weight=3, opacity=0.7
        ).add_to(m)
    m.save(output_path)

def plot_cost_savings(results_df: pd.DataFrame, output_path: str):
    """Generates a bar chart of cost savings per group using Matplotlib."""
    if results_df.empty: return

    plt.figure(figsize=(12, 7))
    plt.bar(results_df['group_id'], results_df['cost_savings_pct'], color='#4CAF50')
    plt.title('Estimated Cost Savings per Group', fontsize=16)
    plt.xlabel('Group ID', fontsize=12)
    plt.ylabel('Savings (%)', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def plot_user_density_heatmap(user_df: pd.DataFrame, output_path: str):
    """Generates a 2D histogram heatmap of user starting locations using Matplotlib."""
    if user_df.empty: return

    plt.figure(figsize=(10, 10))
    plt.hist2d(x=user_df['start_long'], y=user_df['start_lat'], bins=50, cmap='viridis')
    plt.colorbar(label='Number of Users')
    plt.title('User Density Heatmap (Start Locations)', fontsize=16)
    plt.xlabel('Longitude', fontsize=12)
    plt.ylabel('Latitude', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def plot_preference_distribution(user_df: pd.DataFrame, output_path: str):
    """Generates a pie chart for a key user preference (e.g., smoking)."""
    if user_df.empty or 'smoking_no' not in user_df.columns or 'smoking_yes' not in user_df.columns: return

    smoking_counts = user_df[['smoking_no', 'smoking_yes']].sum()
    smoking_counts.index = ['Non-Smoking', 'Smoking']
    
    plt.figure(figsize=(8, 8))
    plt.pie(smoking_counts, labels=smoking_counts.index, autopct='%1.1f%%', startangle=90, colors=['#4CAF50', '#F44336'])
    plt.title('Distribution of Smoking Preference', fontsize=16)
    plt.ylabel('') # Hides the 'None' label on the y-axis
    plt.savefig(output_path)
    plt.close()

def plot_match_graph(G: nx.Graph, output_path: str):
    """Generates a PNG image of the user match graph."""
    if G.number_of_nodes() == 0: return

    # For large graphs, a subgraph provides a clearer visualization
    if G.number_of_nodes() > 150:
        nodes = list(G.nodes())
        G = G.subgraph(nodes[:150])

    plt.figure(figsize=(14, 14))
    pos = nx.spring_layout(G, seed=42)
    nx.draw(G, pos, node_size=50, width=0.5, alpha=0.8, with_labels=False)
    plt.title('User Compatibility Graph (Subgraph View)', fontsize=16)
    plt.savefig(output_path)
    plt.close()
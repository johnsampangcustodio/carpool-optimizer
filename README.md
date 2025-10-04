# **Carpool Optimizer**

### Overview

Python command-line application; optimizes carpool pairings from ride-request data to minimize travel costs and CO2 emissions, addressing urban mobility and sustainability challenges. Designed as a non-web-based prototype, focused on validating a core matching algorithm.

### Methodology

Multi-step pipeline:





1. Takes in CSV ride-request data, cleans data, and derives missing features (e.g., destination coordinates).



2. Utilizes KMeans clustering (Scikit-learn) to group users by geographic proximity.



3. Constructs weighted compatibility graph (NetworkX) with edges representing feasible matches based on proximity, destination, and user preferences. A maximum weight matching algorithm forms capacity-aware carpool groups.



4. Outputs a CSV file detailing matched groups and an interactive HTML map (Folium) visualizing optimized routes.

### Tech Stack




Language: Python 3.9+



Libraries: Pandas, Scikit-learn, NetworkX, Folium, Matplotlib



Dependencies: Specified in requirements.txt

### Execution





Clone the repository and set up the environment:

> git clone <repository-url>

> cd carpool-optimizer

> python -m venv venv

> source venv/bin/activate  # Windows: venv\Scripts\activate

> pip install -r requirements.txt



Prepare data (if using raw Kaggle dataset):

> python adapt_data.py



Run program:

> python main.py --input data/rideshare_adapted.csv

### Scope and Limitations

This prototype is designed for small-scale datasets (~500 users) and is not optimized for large-scale or real-time performance. It employs Haversine distance for calculations, excluiding live traffic API integration for real-time route or ETA data.

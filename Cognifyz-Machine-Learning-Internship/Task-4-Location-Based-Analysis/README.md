# Cognifyz Machine Learning Internship — Task 4
## Location-Based Analysis

This project follows the Task 4 instructions in the supplied Cognifyz internship PDF.

### Objective
Explore restaurant latitude/longitude, visualize geographical distribution, compare concentration by city/locality, calculate city-level ratings/cuisine/price statistics, and identify location patterns.

### Run in VS Code
1. Extract the Task 4 ZIP and open this folder in VS Code.
2. In Terminal run: `pip install -r requirements.txt`
3. Run: `python src/location_analysis.py`

The ZIP includes the original dataset at `data/raw/Dataset.csv`.

### Outputs
- City-wise statistics and top-city counts under `data/processed/`
- Charts and an interactive Folium map under `figures/`
- Full report under `reports/`

### Data validation
Only records with non-missing coordinates in valid latitude/longitude ranges and not (0,0) are mapped. Missing ratings are excluded from city mean calculations. City rating comparisons in the report use a minimum of 20 restaurant records.

### Dataset findings
- 9,551 records; 21 columns; 141 distinct city labels.
- 9,054 records have usable coordinates.
- New Delhi has 5,473 records, followed by Gurgaon (1,118) and Noida (1,080).
- Mean aggregate rating is approximately 2.666 (missing ratings excluded).
- Among cities with at least 20 records, London has the highest average rating in this dataset (4.535 across 20 records). This is descriptive, not causal.

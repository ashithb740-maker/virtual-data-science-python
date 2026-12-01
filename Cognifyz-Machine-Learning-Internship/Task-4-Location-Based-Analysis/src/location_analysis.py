from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/Dataset.csv"
OUT, FIG = ROOT / "data/processed", ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(DATA)
for c in ["Latitude", "Longitude", "Aggregate rating", "Price range"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
geo = df.dropna(subset=["Latitude", "Longitude"]).copy()
geo = geo[geo["Latitude"].between(-90,90) & geo["Longitude"].between(-180,180) & ~((geo["Latitude"]==0)&(geo["Longitude"]==0))]
city = df.groupby("City").agg(restaurant_count=("Restaurant ID","count"), average_rating=("Aggregate rating","mean"), median_price_range=("Price range","median"), unique_cuisine_tags=("Cuisines",lambda s:s.dropna().str.split(", ").explode().nunique())).reset_index()
city.to_csv(OUT/"city_wise_statistics.csv",index=False)
df["City"].value_counts().head(20).rename_axis("City").reset_index(name="Restaurant count").to_csv(OUT/"top_20_cities_by_restaurant_count.csv",index=False)
geo[["Restaurant ID","Restaurant Name","City","Locality","Latitude","Longitude","Aggregate rating"]].to_csv(OUT/"valid_geographical_records.csv",index=False)
counts=df["City"].value_counts().head(12).sort_values()
ax=counts.plot(kind="barh",figsize=(11,6),title="Top 12 Cities by Number of Restaurants"); ax.set_xlabel("Restaurant count"); plt.tight_layout(); plt.savefig(FIG/"01_top_cities_restaurant_count.png",dpi=180); plt.close()
rating=city[city.restaurant_count>=20].dropna(subset=["average_rating"]).nlargest(12,"average_rating").sort_values("average_rating")
ax=rating.plot(x="City",y="average_rating",kind="barh",legend=False,figsize=(11,6),title="Highest Average-Rated Cities (at least 20 restaurants)"); ax.set_xlabel("Average aggregate rating"); ax.set_xlim(0,5); plt.tight_layout(); plt.savefig(FIG/"02_city_average_ratings.png",dpi=180); plt.close()
plt.figure(figsize=(11,7)); sc=plt.scatter(geo.Longitude,geo.Latitude,c=geo["Aggregate rating"].fillna(0),s=8,alpha=.45); plt.colorbar(sc,label="Rating (0 means missing)"); plt.title("Restaurant Geographical Distribution"); plt.xlabel("Longitude"); plt.ylabel("Latitude"); plt.tight_layout(); plt.savefig(FIG/"03_geographical_distribution.png",dpi=180); plt.close()
price=df["Price range"].value_counts().sort_index(); ax=price.plot(kind="bar",figsize=(10,6),title="Restaurant Counts by Price Range"); ax.set_xlabel("Price range"); ax.set_ylabel("Restaurant count"); plt.tight_layout(); plt.savefig(FIG/"04_price_range_distribution.png",dpi=180); plt.close()
try:
 import folium
 from folium.plugins import MarkerCluster
 m=folium.Map(location=[geo.Latitude.median(),geo.Longitude.median()],zoom_start=2); cluster=MarkerCluster().add_to(m)
 for _,r in geo.iterrows():
  rt="Not rated" if pd.isna(r["Aggregate rating"]) else f'{r["Aggregate rating"]:.1f}/5'
  folium.CircleMarker([r.Latitude,r.Longitude],radius=3,fill=True,popup=f'{r["Restaurant Name"]}<br>{r.City}<br>{r.Locality}<br>Rating: {rt}').add_to(cluster)
 m.save(str(FIG/"restaurant_location_map.html"))
except ImportError: print("Install folium for interactive map support.")
summary={"dataset_rows":int(len(df)),"dataset_columns":int(df.shape[1]),"unique_cities":int(df.City.nunique()),"valid_coordinate_records":int(len(geo)),"invalid_or_missing_coordinate_records":int(len(df)-len(geo)),"overall_mean_rating":round(float(df["Aggregate rating"].mean()),3),"missing_cuisine_records":int(df.Cuisines.isna().sum())}
(OUT/"analysis_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
print(json.dumps(summary,indent=2))

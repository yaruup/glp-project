# GLP-1 County Hotspot Analysis

```text
GLP_Project/
├── lisa_analysis.py
├── data/
│   ├── glp1_county_rates_map_ready.csv
│   └── county_shapefile/cb_2024_us_county_500k.shp
└── results/
```

Shapefile: https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_county_500k.zip

```bash
pip install -r requirements.txt --break-system-packages
python3 lisa_analysis.py
```

Output: `results/lisa_results.csv`

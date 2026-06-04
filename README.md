# Joblib ML Classifier (QGIS Plugin)
This QGIS plugin can apply trained scikit-learn models to vector datasets and visualize the predictions directly in QGIS. It can load any scikit-learn compatible model saved as a .joblib file and automatically detect model feature names when available. The classification can be run on most common geospatial data formats including:  GeoParquet, GeoPackage (GPKG), Shapefile (SHP), FlatGeobuf (FGB), GeoJSON, CSV and any vector format supported by QGIS.

![example_accuracy_water_classifier_with_snow cover.png](figures%2Fexample_accuracy_water_classifier_with_snow%20cover.png)

---
## Install from ZIP

1.  Download the plugin as a `.zip` file
2.  Open QGIS → Plugins → Manage and Install Plugins
3.  Click **Install from ZIP**
4.  Select the `.zip` file
5.  Click **Install Plugin**

## Requirements

The plugin was tested on QGIS 3.x releases. The plugin requires `numpy`, `joblib` and `scikit-learn` to be available in QGIS's Python environment. Additionally, `pyarrow` and `geopandas` to enable fast reading of files. If these packages are unavailable, the plugin automatically falls back to the QGIS layer API.

Packages can be installed by opening the QGIS Python console and running:

```python
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", 
                "joblib", 
                "scikit-learn", 
                "numpy", 
                "pyarrow", 
                "geopandas",
                ])
```

Afterwards, restart QGIS to activate the packages.

---
## Preparing a Model

Train and save a scikit-learn classifier:

```python
from sklearn.ensemble import RandomForestClassifier
import joblib

model = RandomForestClassifier()
model.fit(X_train, y_train)

joblib.dump(model, "model.joblib")
```

For the best experience, train using a pandas DataFrame so feature names are preserved:

```python
model.fit(training_dataframe, labels)
```
This allows the plugin to automatically populate the required feature columns.

When wanting to use the ICESat-2 water classifier used in the example, this is possible by using the [ICESat-2 automatic water detection](https://github.com/HeikoRotteveel/ICESat-2_automatic_water_detection.git).

---

## Usage



### 1. Load a Model

* Open the **Model** tab.
* Select a `.joblib` file.
* Click **Load Model**.
* Verify that the feature columns match those used during training.

### 2. Select Data

* Open the **Data** tab.
* Choose a data source:

  * **Auto-detect** (recommended)
  * **Specific file**
  * **QGIS layer reader**
* For CSV files, specify the longitude and latitude column names.
* Optionally limit processing to selected features only.

### 3. Choose a Display Mode

Open the **Colouring** tab and select one of the following options:

* **Prediction** – colour points by predicted class.
* **Accuracy** – show correct vs. incorrect predictions (requires a ground truth column).
* **TP/TN/FP/FN** – binary classification breakdown (requires a ground truth column).
* **Confidence** – colour points by prediction confidence.

### 4. Run the Classifier

Click **Run Classifier**.

A new layer named **ML Results** will be added to the current QGIS project and styled automatically according to the selected display mode.


---

## Performance Notes

For large datasets:

* Use GeoParquet where possible; GeoParquet is typically fastest.
* Using geopandas is usually much faster than reading through QGIS. Installing `geopandas` and `pyarrow` is therefore highly encouraged.

---
## Other
* The [QGIS Plugin Development Documentation](https://docs.qgis.org/3.44/en/docs/pyqgis_developer_cookbook/plugins/index.html) was of great help!
* © 2026. This work is openly licensed via CC BY 4.0.
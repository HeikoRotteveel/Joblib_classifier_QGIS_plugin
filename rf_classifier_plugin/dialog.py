"""
Joblib ML Classifier Plugin for QGIS

This plugin allows you to load a scikit-learn-compatible model from a .joblib file,
apply it to a vector layer in QGIS, and visualize the predictions with custom styling.
It supports various data sources (fast file formats or direct QGIS layer reading) and
offers multiple colouring modes (predicted class, accuracy, TP/FP breakdown, confidence).

The plugin is structured as a multi-tab dialog guiding the user through the workflow:
    1. Load the model and inspect its features and classes.
    2. Select the data source and specify coordinate columns if needed.
    3. Choose the colouring mode and customize class names and colours.
    4. Run the classifier and view the results in a new layer.

Thanks to the great documentation provided by QGIS:
https://docs.qgis.org/3.44/en/docs/pyqgis_developer_cookbook/plugins/index.html

Author: H.B. Rotteveel
Data 04/06/2026
"""

import numpy as np
import pandas as pd
import colorsys
from pathlib import Path

from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout,
    QLabel, QLineEdit, QPushButton, QFileDialog, QMessageBox,
    QProgressBar, QCheckBox, QGroupBox, QRadioButton, QComboBox,
    QColorDialog, QScrollArea, QWidget, QTabWidget, QSizePolicy,
    QFrame, QSpacerItem
)
from qgis.PyQt.QtCore import QVariant, Qt
from qgis.PyQt.QtGui import QColor, QFont
from qgis.core import (
    QgsVectorLayer, QgsRendererCategory, QgsCategorizedSymbolRenderer,
    QgsGraduatedSymbolRenderer, QgsRendererRange,
    QgsMarkerSymbol, QgsField, QgsFeature, QgsGeometry, QgsPointXY,
    QgsProject
)

RESULT_COL = "ml_result"
DEFAULT_COLORS = [
    "#2980b9", "#27ae60", "#e74c3c", "#f39c12", "#8e44ad",
    "#16a085", "#d35400", "#2c3e50", "#c0392b", "#1abc9c",
]

# Helpers
def _make_symbol(color_hex, size="2"):
    return QgsMarkerSymbol.createSimple({"color": color_hex, "size": size, "outline_style": "no"})

def _section_label(text):
    lbl = QLabel(text)
    font = QFont()
    font.setBold(True)
    lbl.setFont(font)
    return lbl

def _divider():
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setFrameShadow(QFrame.Sunken)
    return line


# Reusable widgets
class ColorButton(QPushButton):
    def __init__(self, color="#2980b9", parent=None):
        super().__init__(parent)
        self.setFixedSize(36, 24)
        self.set_color(color)
        self.clicked.connect(self._pick)

    def set_color(self, hex_color):
        self._color = hex_color
        self.setStyleSheet(f"background-color:{hex_color}; border:1px solid #666; border-radius:3px;")

    def color(self):
        return self._color

    def _pick(self):
        c = QColorDialog.getColor(QColor(self._color), self)
        if c.isValid():
            self.set_color(c.name())


class ClassRow(QWidget):
    """One row in the class editor: model value | display name | colour swatch."""
    def __init__(self, model_value, display_name, color, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(8)

        # Model value (read-only tag)
        tag = QLabel(str(model_value))
        tag.setFixedWidth(80)
        tag.setStyleSheet(
            "background:#eee; border:1px solid #ccc; border-radius:3px;"
            "padding:1px 4px; color:#555;"
        )
        tag.setAlignment(Qt.AlignCenter)
        self._model_value = str(model_value)

        # Editable display name
        self.name_edit = QLineEdit(display_name)
        self.name_edit.setPlaceholderText("Display name …")

        # Colour picker
        self.color_btn = ColorButton(color)

        layout.addWidget(tag)
        layout.addWidget(self.name_edit, 1)
        layout.addWidget(self.color_btn)

    def model_value(self):
        return self._model_value

    def display_name(self):
        return self.name_edit.text().strip() or self._model_value

    def color(self):
        return self.color_btn.color()


class FilePicker(QWidget):
    """Label + line edit + browse button in one widget."""
    def __init__(self, placeholder, filter_str, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        btn = QPushButton("Browse …")
        btn.setFixedWidth(80)
        btn.clicked.connect(lambda: self._browse(filter_str))
        layout.addWidget(self.edit)
        layout.addWidget(btn)

    def _browse(self, filter_str):
        path, _ = QFileDialog.getOpenFileName(self, "Select file", "", filter_str)
        if path:
            self.edit.setText(path)

    def text(self):
        return self.edit.text().strip()

    def setText(self, t):
        self.edit.setText(t)


# Main dialog
class MLClassifierDialog(QDialog):
    def __init__(self, iface):
        super().__init__(iface.mainWindow())
        self.iface = iface
        self.model = None
        self.model_classes = []
        self._class_rows = []
        self.setWindowTitle("ML Classifier")
        self.setMinimumWidth(580)
        self.setMinimumHeight(640)
        self._build_ui()

    # UI construction
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(0)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        root.addWidget(self.tabs)

        self._build_tab_model()
        self._build_tab_data()
        self._build_tab_colour()
        self._build_run_bar(root)

    # Tab 1: Model
    def _build_tab_model(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setSpacing(10)

        # File picker
        v.addWidget(_section_label("Model file"))
        self.model_picker = FilePicker(
            "Path to model.joblib …",
            "Joblib files (*.joblib);;All files (*)"
        )
        v.addWidget(self.model_picker)

        load_btn = QPushButton("⬆  Load model")
        load_btn.setMinimumHeight(30)
        load_btn.clicked.connect(self._load_model)
        v.addWidget(load_btn)

        v.addWidget(_divider())

        # Status card
        v.addWidget(_section_label("Model info"))
        self.model_status = QLabel("No model loaded yet.")
        self.model_status.setWordWrap(True)
        self.model_status.setStyleSheet(
            "background:#f7f7f7; border:1px solid #ddd; border-radius:4px;"
            "padding:8px; color:#555;"
        )
        self.model_status.setMinimumHeight(60)
        v.addWidget(self.model_status)

        v.addWidget(_divider())

        # Feature columns
        v.addWidget(_section_label("Feature columns"))
        feat_note = QLabel(
            "Auto-filled from the model when available. "
            "Edit manually if needed (comma-separated, must match training order)."
        )
        feat_note.setWordWrap(True)
        feat_note.setStyleSheet("color:#666; font-size:11px;")
        v.addWidget(feat_note)

        self.features_edit = QLineEdit()
        self.features_edit.setPlaceholderText("col1, col2, col3 …")
        v.addWidget(self.features_edit)

        v.addStretch()
        self.tabs.addTab(w, "① Model")

    # Tab 2: Data
    def _build_tab_data(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setSpacing(10)

        # Source selector
        v.addWidget(_section_label("Data source"))
        src_note = QLabel(
            "Choose where to read data from. "
            "Fast formats are read directly with pandas/geopandas, which is "
            "much quicker than going through the QGIS layer API."
        )
        src_note.setWordWrap(True)
        src_note.setStyleSheet("color:#666; font-size:11px;")
        v.addWidget(src_note)

        self.src_auto_rb    = QRadioButton("Auto-detect from active layer (recommended)")
        self.src_file_rb    = QRadioButton("Choose a specific file")
        self.src_qgis_rb    = QRadioButton("Force QGIS layer reader (slow, any format)")
        self.src_auto_rb.setChecked(True)
        for rb in [self.src_auto_rb, self.src_file_rb, self.src_qgis_rb]:
            v.addWidget(rb)
            rb.toggled.connect(self._update_data_ui)

        # File picker (shown only for src_file_rb)
        self.file_picker_box = QGroupBox("File")
        fp_layout = QVBoxLayout(self.file_picker_box)
        self.file_picker = FilePicker(
            "Path to file …",
            "Geospatial files (*.parquet *.geoparquet *.gpkg *.shp "
            "*.fgb *.geojson *.json *.csv);;All files (*)"
        )
        fp_layout.addWidget(self.file_picker)

        # Supported formats badge
        fmt_label = QLabel(
            "⚡ Fast: GeoParquet · GeoPackage · Shapefile · FlatGeobuf · GeoJSON · CSV\n"
            "🐢 Slow fallback: any other format via QGIS"
        )
        fmt_label.setStyleSheet("color:#666; font-size:11px;")
        fp_layout.addWidget(fmt_label)
        v.addWidget(self.file_picker_box)

        v.addWidget(_divider())

        # Coordinate columns (CSV only)
        self.coord_box = QGroupBox("Coordinate columns  (CSV only — ignored for spatial formats)")
        coord_form = QFormLayout(self.coord_box)
        self.lon_col_edit = QLineEdit("lon")
        self.lat_col_edit = QLineEdit("lat")
        coord_form.addRow("Longitude / X column:", self.lon_col_edit)
        coord_form.addRow("Latitude  / Y column:", self.lat_col_edit)
        v.addWidget(self.coord_box)

        v.addWidget(_divider())

        # Selection filter
        v.addWidget(_section_label("Feature filter"))
        self.selected_only_cb = QCheckBox(
            "Apply only to selected features  (uncheck to run on entire layer)"
        )
        self.selected_only_cb.setChecked(True)
        v.addWidget(self.selected_only_cb)

        v.addStretch()
        self._update_data_ui()
        self.tabs.addTab(w, "② Data")

    def _update_data_ui(self):
        self.file_picker_box.setVisible(self.src_file_rb.isChecked())

    # Tab 3: Colouring
    def _build_tab_colour(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setSpacing(10)

        # Mode selector
        v.addWidget(_section_label("Colouring mode"))
        self.mode_prediction = QRadioButton(
            "Prediction — colour each predicted class"
        )
        self.mode_accuracy   = QRadioButton(
            "Accuracy — correct (✓) vs wrong (✗)"
        )
        self.mode_tp_fp      = QRadioButton(
            "TP / TN / FP / FN — binary ground truth breakdown"
        )
        self.mode_confidence = QRadioButton(
            "Confidence — gradient  🔴 low → 🟢 high"
        )
        self.mode_prediction.setChecked(True)
        for rb in [self.mode_prediction, self.mode_accuracy,
                   self.mode_tp_fp, self.mode_confidence]:
            v.addWidget(rb)
            rb.toggled.connect(self._update_colour_ui)

        v.addWidget(_divider())

        # Ground truth column
        self.gt_box = QGroupBox("Ground truth column  (required for Accuracy and TP/TN/FP/FN)")
        gt_layout = QHBoxLayout(self.gt_box)
        self.gt_combo = QComboBox()
        self.gt_combo.setEditable(True)
        self.gt_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        gt_layout.addWidget(QLabel("Column:"))
        gt_layout.addWidget(self.gt_combo)
        v.addWidget(self.gt_box)

        v.addWidget(_divider())

        # Class editor (prediction mode)
        self.pred_box = QGroupBox(
            "Class colours & names  "
            "(populated after model load — grey tag = model value, text field = display name)"
        )
        pred_v = QVBoxLayout(self.pred_box)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(220)
        self.class_container = QWidget()
        self.class_inner = QVBoxLayout(self.class_container)
        self.class_inner.setAlignment(Qt.AlignTop)
        self.class_inner.setSpacing(4)
        scroll.setWidget(self.class_container)
        pred_v.addWidget(scroll)
        v.addWidget(self.pred_box)

        # Fixed colour editor (accuracy / TP-FP)
        self.fixed_box = QGroupBox("Colours")
        fixed_grid = QGridLayout(self.fixed_box)
        fixed_grid.setSpacing(8)

        def _color_row(grid, row, label_a, color_a, label_b=None, color_b=None):
            grid.addWidget(QLabel(label_a), row, 0)
            btn_a = ColorButton(color_a)
            grid.addWidget(btn_a, row, 1)
            if label_b:
                grid.addWidget(QLabel(label_b), row, 2)
                btn_b = ColorButton(color_b)
                grid.addWidget(btn_b, row, 3)
                return btn_a, btn_b
            return btn_a, None

        self.color_correct, self.color_wrong = _color_row(
            fixed_grid, 0, "Correct ✓", "#2ecc71", "Wrong ✗", "#e74c3c"
        )
        self.color_tp, self.color_tn = _color_row(
            fixed_grid, 1, "True Positive (TP)", "#2ecc71", "True Negative (TN)", "#3498db"
        )
        self.color_fp, self.color_fn = _color_row(
            fixed_grid, 2, "False Positive (FP)", "#e67e22", "False Negative (FN)", "#e74c3c"
        )
        v.addWidget(self.fixed_box)

        v.addStretch()
        self._update_colour_ui()
        self._populate_gt_combo()
        self.tabs.addTab(w, "③ Colouring")

    def _update_colour_ui(self):
        needs_gt   = self.mode_accuracy.isChecked() or self.mode_tp_fp.isChecked()
        pred_mode  = self.mode_prediction.isChecked()
        fixed_mode = self.mode_accuracy.isChecked() or self.mode_tp_fp.isChecked()

        self.gt_box.setVisible(needs_gt)
        self.pred_box.setVisible(pred_mode)
        self.fixed_box.setVisible(fixed_mode)

    def _populate_gt_combo(self):
        self.gt_combo.clear()
        layer = self.iface.activeLayer()
        if isinstance(layer, QgsVectorLayer):
            for f in layer.fields():
                self.gt_combo.addItem(f.name())

    # Run bar (always visible at bottom)
    def _build_run_bar(self, root):
        bar = QWidget()
        bar.setStyleSheet("background:#f0f0f0; border-top:1px solid #ccc;")
        bv = QVBoxLayout(bar)
        bv.setContentsMargins(8, 6, 8, 6)
        bv.setSpacing(4)

        self.run_btn = QPushButton("▶   Run classifier")
        self.run_btn.setMinimumHeight(34)
        self.run_btn.setEnabled(False)
        self.run_btn.setStyleSheet(
            "QPushButton { background:#2980b9; color:white; border-radius:4px; font-weight:bold; }"
            "QPushButton:disabled { background:#aaa; }"
            "QPushButton:hover { background:#3498db; }"
        )
        self.run_btn.clicked.connect(self._run)
        bv.addWidget(self.run_btn)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        bv.addWidget(self.progress)

        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        self.result_label.setStyleSheet("color:#333; font-size:11px;")
        bv.addWidget(self.result_label)

        root.addWidget(bar)

    # Model loading
    def _load_model(self):
        path = self.model_picker.text()
        if not path or not Path(path).exists():
            QMessageBox.warning(self, "File not found", "Select a valid .joblib file first.")
            return
        try:
            import joblib
            self.model = joblib.load(path)
            self.model_classes = list(getattr(self.model, "classes_", []))

            # Auto-fill features — always overwrite from model
            feature_names = getattr(self.model, "feature_names_in_", None)
            if feature_names is not None:
                self.features_edit.setText(", ".join(str(f) for f in feature_names))

            # Build status card
            n_est = getattr(self.model, "n_estimators", "—")
            max_d = getattr(self.model, "max_depth",    "—")
            n_feat = getattr(self.model, "n_features_in_", "—")
            cls_str = ", ".join(str(c) for c in self.model_classes) or "—"
            self.model_status.setText(
                f"<b>{type(self.model).__name__}</b>  ·  {Path(path).name}<br>"
                f"Estimators: {n_est}  ·  Max depth: {max_d}  ·  Features: {n_feat}<br>"
                f"Classes: {cls_str}"
            )
            self.model_status.setStyleSheet(
                "background:#edfaed; border:1px solid #a3d9a5; border-radius:4px;"
                "padding:8px; color:#333;"
            )

            self._build_class_rows()
            self._populate_gt_combo()
            self.run_btn.setEnabled(True)
            self.tabs.setCurrentIndex(1)   # jump to Data tab
        except Exception as e:
            QMessageBox.critical(self, "Failed to load model", str(e))

    def _build_class_rows(self):
        for row in self._class_rows:
            row.setParent(None)
        self._class_rows = []

        for i, cls in enumerate(self.model_classes):
            color = DEFAULT_COLORS[i % len(DEFAULT_COLORS)]
            row   = ClassRow(cls, str(cls), color)
            self._class_rows.append(row)
            self.class_inner.addWidget(row)


    # Running the classifier and building the result layer
    def _run(self):
        if self.model is None:
            QMessageBox.warning(self, "No model", "Load a model first (tab ①).")
            return

        features_raw = self.features_edit.text().strip()
        if not features_raw:
            QMessageBox.warning(self, "No features",
                                "Enter or auto-fill feature column names (tab ①).")
            return
        features = [f.strip() for f in features_raw.split(",") if f.strip()]

        layer = self.iface.activeLayer()
        if not isinstance(layer, QgsVectorLayer):
            QMessageBox.warning(self, "No layer", "Make a vector layer active in QGIS.")
            return

        accuracy_mode = self.mode_accuracy.isChecked()
        tp_fp_mode = self.mode_tp_fp.isChecked()
        confidence_mode = self.mode_confidence.isChecked()
        prediction_mode = self.mode_prediction.isChecked()
        needs_gt = accuracy_mode or tp_fp_mode
        gt_col = self.gt_combo.currentText().strip() if needs_gt else None

        self.progress.setMaximum(4)
        self.progress.setValue(0)
        self.result_label.setText("Reading data …")

        # Stage 1: load
        df, lon_col, lat_col = self._load(layer, features, gt_col)
        if df is None:
            return

        if self.selected_only_cb.isChecked():
            sel_ids = layer.selectedFeatureIds()
            if not sel_ids:
                QMessageBox.warning(self, "No selection",
                                    "No features selected, or uncheck the filter in tab ②.")
                return
            df = df.iloc[sorted(sel_ids)].reset_index(drop=True)

        n = len(df)
        self.progress.setValue(1)

        # Stage 2: predict
        self.result_label.setText(f"Running model on {n:,} points …")
        X = df[features].values.astype(np.float64)
        try:
            if hasattr(self.model, "predict_proba"):
                proba      = self.model.predict_proba(X)
                preds      = self.model.classes_[proba.argmax(axis=1)]
                confidence = proba.max(axis=1)
            else:
                preds      = self.model.predict(X)
                confidence = np.ones(n)
        except Exception as e:
            QMessageBox.critical(self, "Prediction error", str(e))
            return

        self.progress.setValue(2)

        # Stage 3: compute result column + choose renderer
        if confidence_mode:
            results      = confidence
            result_field = QgsField(RESULT_COL, QVariant.Double)
            renderer     = self._renderer_confidence(
                float(confidence.min()), float(confidence.max())
            )
            summary = (
                f"{n:,} points  ·  "
                f"Mean confidence: {confidence.mean():.3f}  "
                f"(min {confidence.min():.3f} / max {confidence.max():.3f})"
            )

        elif tp_fp_mode:
            if gt_col not in df.columns:
                QMessageBox.critical(self, "Missing column",
                                     f"Ground truth column '{gt_col}' not in data.")
                return
            pos = self.model_classes[1] if len(self.model_classes) == 2 \
                          else self.model_classes[0]
            truth  = df[gt_col].values
            tp = (preds == pos) & (truth == pos)
            tn = (preds != pos) & (truth != pos)
            fp = (preds == pos) & (truth != pos)
            fn = (preds != pos) & (truth == pos)
            results      = np.where(tp, "TP", np.where(tn, "TN",
                           np.where(fp, "FP", "FN")))
            result_field = QgsField(RESULT_COL, QVariant.String)
            renderer     = self._renderer_tp_fp()
            summary = (
                f"{n:,} points  ·  "
                f"TP {tp.sum():,}  TN {tn.sum():,}  "
                f"FP {fp.sum():,}  FN {fn.sum():,}"
            )

        elif accuracy_mode:
            if gt_col not in df.columns:
                QMessageBox.critical(self, "Missing column",
                                     f"Ground truth column '{gt_col}' not in data.")
                return
            truth        = df[gt_col].values
            correct      = preds.astype(str) == truth.astype(str)
            results      = np.where(correct, "correct", "wrong")
            result_field = QgsField(RESULT_COL, QVariant.String)
            renderer     = self._renderer_accuracy()
            nc = int(correct.sum())
            summary = (
                f"{n:,} points  ·  "
                f"Correct: {nc:,} ({nc/n:.1%})  ·  "
                f"Wrong: {n-nc:,} ({(n-nc)/n:.1%})"
            )

        else:  # prediction
            results      = np.array([str(p) for p in preds])
            result_field = QgsField(RESULT_COL, QVariant.String)
            renderer     = self._renderer_prediction()
            unique, counts = np.unique(results, return_counts=True)
            # Use display names in summary
            name_map = {r.model_value(): r.display_name() for r in self._class_rows}
            parts    = "  ·  ".join(
                f"{name_map.get(u, u)}: {c:,} ({c/n:.1%})"
                for u, c in zip(unique, counts)
            )
            summary = f"{n:,} points  ·  {parts}"

        # Stage 4: build in-memory layer 
        self.result_label.setText("Building result layer …")
        mem = QgsVectorLayer(
            f"Point?crs={layer.crs().authid()}", "ML Results", "memory"
        )
        prov = mem.dataProvider()
        prov.addAttributes([result_field])
        mem.updateFields()

        lons  = df[lon_col].values
        lats  = df[lat_col].values
        CHUNK = 50_000

        mem.startEditing()
        for start in range(0, n, CHUNK):
            end  = min(start + CHUNK, n)
            feats = []
            for i in range(start, end):
                f = QgsFeature()
                f.setGeometry(QgsGeometry.fromPointXY(
                    QgsPointXY(float(lons[i]), float(lats[i]))
                ))
                val = float(results[i]) if confidence_mode else str(results[i])
                f.setAttributes([val])
                feats.append(f)
            prov.addFeatures(feats)
        mem.commitChanges()

        self.progress.setValue(3)

        mem.setRenderer(renderer)
        QgsProject.instance().addMapLayer(mem)
        self.iface.setActiveLayer(mem)

        self.progress.setValue(4)
        self.result_label.setText(f"✓  {summary}")
        self.tabs.setCurrentIndex(3 if self.tabs.count() > 3 else self.tabs.count() - 1)


    # Data loading
    _FAST_SUFFIXES = {".parquet", ".geoparquet", ".gpkg", ".shp",
                      ".fgb", ".geojson", ".json", ".csv"}

    def _load(self, layer, features, gt_col):
        if self.src_qgis_rb.isChecked():
            return self._load_via_qgis(layer, features, gt_col)

        # Resolve file path
        if self.src_file_rb.isChecked():
            path_str = self.file_picker.text()
        else:
            path_str = layer.source().split("|")[0].strip()

        fpath  = Path(path_str)
        suffix = fpath.suffix.lower()

        if not fpath.exists():
            if self.src_file_rb.isChecked():
                QMessageBox.critical(self, "File not found", str(fpath))
                return None, None, None
            # Auto-detect failed — fall back silently
            self.result_label.setText("File not found — using QGIS layer reader …")
            return self._load_via_qgis(layer, features, gt_col)

        if suffix in (".parquet", ".geoparquet"):
            return self._load_parquet(fpath, features, gt_col)
        elif suffix == ".csv":
            return self._load_csv(fpath, features, gt_col)
        elif suffix in (".gpkg", ".shp", ".fgb", ".geojson", ".json"):
            return self._load_geopandas(fpath, features, gt_col, layer)
        else:
            self.result_label.setText(
                f"Format '{suffix}' not natively supported — using QGIS reader …"
            )
            return self._load_via_qgis(layer, features, gt_col)

    def _resolve_cols(self, available, features, gt_col,
                      lon_col=None, lat_col=None):
        missing = [f for f in features if f not in available]
        present = [f for f in features if f in available]
        if missing:
            self.result_label.setText(
                f"Missing columns (NaN fill): {', '.join(missing)}"
            )
        errors = []
        if lon_col and lon_col not in available:
            errors.append(f"Lon column '{lon_col}' not found.")
        if lat_col and lat_col not in available:
            errors.append(f"Lat column '{lat_col}' not found.")
        if gt_col and gt_col not in available:
            errors.append(f"Ground truth column '{gt_col}' not found.")
        if errors:
            QMessageBox.critical(self, "Missing columns", "\n".join(errors))
            return None, None
        return present, missing

    def _load_parquet(self, fpath, features, gt_col):
        try:
            import pyarrow.parquet as pq
            available = set(pq.read_schema(fpath).names)
        except Exception as e:
            QMessageBox.critical(self, "Parquet schema error", str(e))
            return None, None, None

        lon_col, lat_col = "lon", "lat"
        for c in ["lon", "longitude", "x", "X"]:
            if c in available: lon_col = c; break
        for c in ["lat", "latitude", "y", "Y"]:
            if c in available: lat_col = c; break

        present, missing = self._resolve_cols(
            available, features, gt_col, lon_col, lat_col
        )
        if present is None:
            return None, None, None

        cols = list(dict.fromkeys(
            present + [lon_col, lat_col] +
            ([gt_col] if gt_col and gt_col not in present else [])
        ))
        try:
            df = pd.read_parquet(fpath, columns=cols)
        except Exception as e:
            QMessageBox.critical(self, "Parquet read error", str(e))
            return None, None, None

        for col in missing:
            df[col] = np.nan
        return df, lon_col, lat_col

    def _load_geopandas(self, fpath, features, gt_col, layer):
        try:
            import geopandas as gpd
        except ImportError:
            self.result_label.setText(
                "geopandas not installed — falling back to QGIS reader …"
            )
            return self._load_via_qgis(layer, features, gt_col)

        kwargs = {}
        src = layer.source()
        if "layername=" in src:
            kwargs["layer"] = src.split("layername=")[1].split("|")[0].strip()

        try:
            gdf = gpd.read_file(fpath, **kwargs)
        except Exception as e:
            QMessageBox.critical(self, "Read error", str(e))
            return None, None, None

        available        = set(gdf.columns)
        lon_col, lat_col = "__lon__", "__lat__"
        present, missing = self._resolve_cols(available, features, gt_col)
        if present is None:
            return None, None, None

        gdf[lon_col] = gdf.geometry.x
        gdf[lat_col] = gdf.geometry.y
        for col in missing:
            gdf[col] = np.nan

        keep = list(dict.fromkeys(
            features + [lon_col, lat_col] + ([gt_col] if gt_col else [])
        ))
        return gdf[keep].reset_index(drop=True), lon_col, lat_col

    def _load_csv(self, fpath, features, gt_col):
        lon_col = self.lon_col_edit.text().strip() or "lon"
        lat_col = self.lat_col_edit.text().strip() or "lat"
        try:
            available = set(pd.read_csv(fpath, nrows=0).columns)
        except Exception as e:
            QMessageBox.critical(self, "CSV error", str(e))
            return None, None, None

        present, missing = self._resolve_cols(
            available, features, gt_col, lon_col, lat_col
        )
        if present is None:
            return None, None, None

        cols = list(dict.fromkeys(
            present + [lon_col, lat_col] +
            ([gt_col] if gt_col and gt_col not in present else [])
        ))
        try:
            df = pd.read_csv(fpath, usecols=cols)
        except Exception as e:
            QMessageBox.critical(self, "CSV read error", str(e))
            return None, None, None

        for col in missing:
            df[col] = np.nan
        return df, lon_col, lat_col

    def _load_via_qgis(self, layer, features, gt_col):
        field_names = [f.name() for f in layer.fields()]
        bad = [f for f in features if f not in field_names]
        if bad:
            QMessageBox.critical(self, "Missing fields",
                                 f"Layer missing: {', '.join(bad)}")
            return None, None, None

        lon_col, lat_col = "__lon__", "__lat__"
        fidx   = [layer.fields().indexFromName(c) for c in features]
        gt_idx = layer.fields().indexFromName(gt_col) if gt_col else None

        rows, lons, lats, gt_vals = [], [], [], []
        for feat in layer.getFeatures():
            attrs = feat.attributes()
            rows.append([attrs[i] for i in fidx])
            pt = feat.geometry().asPoint()
            lons.append(pt.x()); lats.append(pt.y())
            if gt_idx is not None:
                gt_vals.append(attrs[gt_idx])

        df = pd.DataFrame(rows, columns=features)
        df[lon_col] = lons
        df[lat_col] = lats
        if gt_col and gt_vals:
            df[gt_col] = gt_vals
        return df, lon_col, lat_col

    # Renderers
    def _renderer_prediction(self):
        cats = []
        for row in self._class_rows:
            cats.append(QgsRendererCategory(
                row.model_value(),
                _make_symbol(row.color()),
                row.display_name()
            ))
        return QgsCategorizedSymbolRenderer(RESULT_COL, cats)

    def _renderer_accuracy(self):
        return QgsCategorizedSymbolRenderer(RESULT_COL, [
            QgsRendererCategory(
                "correct", _make_symbol(self.color_correct.color()), "Correct ✓"
            ),
            QgsRendererCategory(
                "wrong", _make_symbol(self.color_wrong.color()), "Wrong ✗"
            ),
        ])

    def _renderer_tp_fp(self):
        return QgsCategorizedSymbolRenderer(RESULT_COL, [
            QgsRendererCategory("TP", _make_symbol(self.color_tp.color()), "True Positive"),
            QgsRendererCategory("TN", _make_symbol(self.color_tn.color()), "True Negative"),
            QgsRendererCategory("FP", _make_symbol(self.color_fp.color()), "False Positive"),
            QgsRendererCategory("FN", _make_symbol(self.color_fn.color()), "False Negative"),
        ])

    def _renderer_confidence(self, min_val, max_val):
        step   = (max_val - min_val) / 10
        ranges = []
        for i in range(10):
            lo = min_val + i * step
            hi = min_val + (i + 1) * step
            r, g, b = colorsys.hsv_to_rgb((i / 10) * 0.33, 0.85, 0.9)
            color = "#{:02x}{:02x}{:02x}".format(int(r*255), int(g*255), int(b*255))
            ranges.append(QgsRendererRange(
                lo, hi, _make_symbol(color), f"{lo:.2f} – {hi:.2f}"
            ))
        return QgsGraduatedSymbolRenderer(RESULT_COL, ranges)

from qgis.PyQt.QtWidgets import QAction
from .dialog import MLClassifierDialog


class RFClassifierPlugin:
    def __init__(self, iface):
        self.iface  = iface
        self.action = None
        self.dialog = None

    def initGui(self):
        self.action = QAction("ML Classifier", self.iface.mainWindow())
        self.action.triggered.connect(self.run)
        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToMenu("ML Classifier", self.action)

    def unload(self):
        self.iface.removePluginMenu("ML Classifier", self.action)
        self.iface.removeToolBarIcon(self.action)

    def run(self):
        if self.dialog is None:
            self.dialog = MLClassifierDialog(self.iface)
        self.dialog.show()
        self.dialog.raise_()

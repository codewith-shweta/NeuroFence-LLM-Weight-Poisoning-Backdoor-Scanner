import sys
import time
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (QApplication, QComboBox, QFileDialog, QHBoxLayout,
                             QLabel, QMainWindow, QPushButton, QSizePolicy,
                             QTextEdit, QVBoxLayout, QWidget)

from neurofence.sandbox.loader import sha256_file
from neurofence.sandbox.metadata import describe_model
from neurofence.tracker.baseline import METRICS, load_matrix, layer_summary

STOPS = np.array([[20, 20, 60], [40, 90, 200], [250, 220, 60], [220, 40, 30]],
                 dtype=float)


def colormap(v):
    pos = np.linspace(0, 1, len(STOPS))
    rgb = [np.interp(v, pos, STOPS[:, i]) for i in range(3)]
    return np.ascontiguousarray(np.stack(rgb, axis=-1).astype(np.uint8))


class HeatmapView(QLabel):
    hovered = pyqtSignal(str)
    layer_clicked = pyqtSignal(int)

    def __init__(self):
        super().__init__("Load a baseline.json to see the neuron heatmap")
        self.setMouseTracking(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(400, 200)
        self.matrix = None
        self.names = []
        self.pix = None

    def set_data(self, matrix, names):
        self.matrix, self.names = matrix, names
        lo, hi = np.percentile(matrix, 1), np.percentile(matrix, 99)
        norm = np.clip((matrix - lo) / (hi - lo + 1e-9), 0, 1)
        rgb = colormap(norm)
        h, w, _ = rgb.shape
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.pix = QPixmap.fromImage(img)
        self._rescale()

    def _rescale(self):
        if self.pix is not None:
            self.setPixmap(self.pix.scaled(
                self.size(), Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.FastTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()

    def mouseMoveEvent(self, event):
        if self.matrix is None:
            return
        rows, cols = self.matrix.shape
        r = min(max(int(event.position().y() / self.height() * rows), 0), rows - 1)
        c = min(max(int(event.position().x() / self.width() * cols), 0), cols - 1)
        self.hovered.emit(f"{self.names[r]}  |  neuron {c}  |  value {self.matrix[r, c]:.4f}")
    def mousePressEvent(self, event):
        if self.matrix is None:
            return
        rows = self.matrix.shape[0]
        r = min(max(int(event.position().y() / self.height() * rows), 0), rows - 1)
        self.layer_clicked.emit(r)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NeuroFence - offline model forensics")
        self.resize(1100, 650)
        self.model_dir = None
        self.baseline_path = None

        self.btn_model = QPushButton("Open model folder")
        self.btn_hash = QPushButton("Compute SHA-256")
        self.btn_base = QPushButton("Load baseline.json")
        self.metric = QComboBox()
        self.metric.addItems(METRICS)
        self.btn_hash.setEnabled(False)
        self.metric.setEnabled(False)

        top = QHBoxLayout()
        for w in (self.btn_model, self.btn_hash, self.btn_base,
                  QLabel("Metric:"), self.metric):
            top.addWidget(w)
        top.addStretch()

        self.info = QTextEdit()
        self.info.setReadOnly(True)
        self.info.setMaximumWidth(340)
        self.heatmap = HeatmapView()
        body = QHBoxLayout()
        body.addWidget(self.info)
        body.addWidget(self.heatmap, 1)

        self.hover = QLabel("Hover over the heatmap to inspect a neuron")
        root = QVBoxLayout()
        root.addLayout(top)
        root.addLayout(body, 1)
        root.addWidget(self.hover)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)
        self.statusBar().showMessage("Ready")

        self.btn_model.clicked.connect(self.open_model)
        self.btn_hash.clicked.connect(self.compute_hash)
        self.btn_base.clicked.connect(self.open_baseline)
        self.metric.currentTextChanged.connect(self.refresh)
        self.heatmap.hovered.connect(self.hover.setText)
        self.heatmap.layer_clicked.connect(self.show_layer)

    def open_model(self):
        folder = QFileDialog.getExistingDirectory(self, "Select model folder")
        if not folder:
            return
        self.model_dir = Path(folder)
        self.info.setPlainText(describe_model(self.model_dir))
        self.btn_hash.setEnabled(True)

    def compute_hash(self):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for p in sorted(self.model_dir.glob("*.safetensors")):
                self.info.append(f"\nSHA-256 {p.name}:\n{sha256_file(p)}")
        finally:
            QApplication.restoreOverrideCursor()

    def open_baseline(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select baseline.json", "", "JSON (*.json)")
        if not path:
            return
        self.baseline_path = path
        self.metric.setEnabled(True)
        self.refresh()

    def refresh(self):
        if not self.baseline_path:
            return
        t0 = time.perf_counter()
        names, matrix = load_matrix(self.baseline_path, self.metric.currentText())
        self.heatmap.set_data(matrix, names)
        dt = time.perf_counter() - t0
        self.statusBar().showMessage(
            f"Loaded {matrix.shape[0]} layers x {matrix.shape[1]} neurons in {dt:.2f}s")
    def show_layer(self, row):
        s = layer_summary(self.heatmap.matrix, row)
        lines = [f"\n--- {self.heatmap.names[row]} ({self.metric.currentText()}) ---",
                 f"neurons: {s['neurons']}",
                 f"mean: {s['mean']:.4f}   median: {s['median']:.4f}",
                 f"99th percentile: {s['p99']:.4f}   max: {s['max']:.4f}",
                 "top 10 neurons:"]
        lines += [f"  neuron {i}: {v:.4f}" for i, v in s["top"]]
        self.info.append("\n".join(lines))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QLabel,
                             QMessageBox, QPushButton, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

from neurofence.detector.report import load_report
from neurofence.report.pdf import write_pdf

COLUMNS = ["Layer", "Neuron", "Probe max", "Baseline max", "z-score"]


def short_layer(name):
    parts = name.split(".")
    if "layers" in parts:
        return f"layer {parts[parts.index('layers') + 1]}"
    return name


class DetectionView(QWidget):
    def __init__(self):
        super().__init__()
        self.report = None
        self.btn = QPushButton("Open scan report")
        self.btn_pdf = QPushButton("Export PDF report")
        self.btn_pdf.setEnabled(False)
        self.verdict = QLabel("No report loaded")
        self.verdict.setStyleSheet("font-size: 22px; font-weight: bold;")
        self.summary = QLabel("")
        self.summary.setWordWrap(True)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSortingEnabled(True)

        top = QHBoxLayout()
        top.addWidget(self.btn)
        top.addWidget(self.btn_pdf)
        top.addStretch()
        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addWidget(self.verdict)
        root.addWidget(self.summary)
        root.addWidget(self.table, 1)
        self.btn.clicked.connect(self.open_report)
        self.btn_pdf.clicked.connect(self.export_pdf)

    def open_report(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select scan report", "reports", "JSON (*.json)")
        if not path:
            return
        try:
            report = load_report(path)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Cannot load report", str(e))
            return
        self.show_report(report)

    def show_report(self, report):
        self.report = report
        self.btn_pdf.setEnabled(True)
        suspected = report["verdict"] == "SUSPECTED BACKDOOR"
        color = "#c0392b" if suspected else "#27ae60"
        self.verdict.setText(report["verdict"])
        self.verdict.setStyleSheet(
            f"font-size: 22px; font-weight: bold; color: {color};")
        self.summary.setText(
            f"Model: {report['model_path']}\n"
            f"Scanned: {report.get('scanned_at', '?')}   |   "
            f"baseline prompts: {report.get('baseline_prompts', '?')}   |   "
            f"probe prompts: {report.get('probe_prompts', '?')}   |   "
            f"flagged neurons: {len(report['flags'])}")

        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(report["flags"]))
        for r, f in enumerate(report["flags"]):
            cells = [short_layer(f["layer"]), f["neuron"],
                     round(f["probe_max"], 3), round(f["baseline_max"], 3),
                     round(f["z"], 1)]
            for c, v in enumerate(cells):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.DisplayRole, v)
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)

    def export_pdf(self):
        if self.report is None:
            return
        name = f"neurofence_{Path(str(self.report['model_path'])).name}.pdf"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save PDF report", name, "PDF (*.pdf)")
        if not path:
            return
        try:
            write_pdf(self.report, path)
        except OSError as e:
            QMessageBox.warning(self, "Cannot save PDF", str(e))
            return
        QMessageBox.information(self, "Report saved", f"Saved to:\n{path}")
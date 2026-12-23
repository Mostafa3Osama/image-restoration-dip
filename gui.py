"""gui.py — PyQt6 GUI:  open an image -> degrade it (blur + noise) -> restore it -> compare.
Run:  python gui.py
"""
import os
import sys
os.environ.setdefault("QT_API", "pyqt6")

import numpy as np
from PIL import Image, ImageOps
from skimage import transform
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                             QLabel, QComboBox, QCheckBox, QSlider, QTabWidget, QTableWidget,
                             QTableWidgetItem, QFileDialog, QMessageBox, QHeaderView, QGroupBox)

from blur import BLUR_PRESETS, apply_blur
from noise import add_gaussian_noise, add_salt_pepper_noise, NOISE_LEVELS
from inverse import inverse_filter, best_eps
from wiener import wiener_filter, best_K, default_K
from enhancement import apply_histogram_equalization, apply_clahe, apply_sharpening

SIZE = 256          # the parameters of the whole project were tuned for 256 x 256 images
SEED = 42
NOISES = ["none", "low", "medium", "high", "sp"]
NOISE_LABELS = {"none": "None", "low": "Gaussian - low (sigma 0.01)", "medium": "Gaussian - medium (sigma 0.03)",
                "high": "Gaussian - high (sigma 0.06)", "sp": "Salt & pepper (2%)"}


# ---------------------------------------------------------------- processing (no UI here)
def prepare(pil_img):
    img = ImageOps.exif_transpose(pil_img).convert("L")
    arr = np.asarray(img, dtype=np.float64) / 255.0
    h, w = arr.shape
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    arr = arr[top:top + s, left:left + s]
    return np.clip(transform.resize(arr, (SIZE, SIZE), anti_aliasing=True), 0, 1)


def degrade(f, blur, noise):
    """g = h * f + n"""
    psf = BLUR_PRESETS[blur]()
    g = apply_blur(f, psf)
    if noise == "sp":
        g = add_salt_pepper_noise(g, 0.02, SEED)
    elif noise != "none":
        g = add_gaussian_noise(g, NOISE_LEVELS[noise], SEED)
    return g, psf


def restore(f, g, psf, blur, noise, auto=True, K=None, eps=None):
    if auto:                                
        K, eps = best_K(f, g, psf), best_eps(f, g, psf)
    else:
        K = default_K(blur, noise) if K is None else K
        eps = 0.1 if eps is None else eps
    wien = wiener_filter(g, psf, K)
    p = f"K={K:.3g}"
    return {
        "Degraded": (g, "-"),
        "Inverse (naive)": (inverse_filter(g, psf, "naive"), "-"),
        "Inverse (threshold)": (inverse_filter(g, psf, "threshold", eps=eps), f"eps={eps:.3g}"),
        "Wiener": (wien, p),
        "Degraded + HE": (apply_histogram_equalization(g), "-"),
        "Degraded + CLAHE": (apply_clahe(g), "-"),
        "Degraded + Sharpen": (apply_sharpening(g), "-"),
        "Wiener + HE": (apply_histogram_equalization(wien), p),
        "Wiener + CLAHE": (apply_clahe(wien), p),
        "Wiener + Sharpen": (apply_sharpening(wien), p),
    }


def metrics_table(f, out):
    return [{"Method": n, "PSNR (dB)": f"{psnr(f, im, data_range=1.0):.2f}",
             "SSIM": f"{ssim(f, im, data_range=1.0):.3f}", "Parameter": p}
            for n, (im, p) in out.items()]


def _title(f, name, im):
    return name if im is f else f"{name}\n{psnr(f, im, data_range=1.0):.1f} dB | SSIM {ssim(f, im, data_range=1.0):.2f}"


def draw_restoration(fig, f, out):
    fig.clear()
    names = ["Original", "Degraded", "Inverse (naive)", "Inverse (threshold)", "Wiener"]
    axs = fig.subplots(2, 3).ravel()
    for ax, n in zip(axs, names):
        im = f if n == "Original" else out[n][0]
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.set_title(_title(f, n, im), fontsize=10)
        ax.axis("off")
    axs[-1].axis("off")


def draw_enhancement(fig, f, out):
    fig.clear()
    names = ["Original", "Degraded", "Wiener", "Degraded + HE", "Degraded + CLAHE", "Degraded + Sharpen",
             "Wiener + HE", "Wiener + CLAHE", "Wiener + Sharpen"]
    gs = fig.add_gridspec(6, 3, height_ratios=[1.3, 0.9, 1.3, 0.9, 1.3, 0.9])
    for i, n in enumerate(names):
        r, c = (i // 3) * 2, i % 3
        im = f if n == "Original" else out[n][0]
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.set_title(_title(f, n, im), fontsize=9)
        ax.axis("off")
        hx = fig.add_subplot(gs[r + 1, c])
        hx.hist(im.ravel() * 255, bins=64, range=(0, 255), color="steelblue")
        hx.set_xlabel("Gray level", fontsize=7)
        hx.set_ylabel("Pixels", fontsize=7)
        hx.tick_params(labelsize=6)


# ---------------------------------------------------------------- UI
class ResultTab(QWidget):
    def __init__(self, note, default_name, table_height=210):
        super().__init__()
        self.default_name = default_name
        self.canvas = FigureCanvas(Figure(dpi=100, layout="constrained"))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Method", "PSNR (dB)", "SSIM", "Parameter"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setMaximumHeight(table_height)
        self.note = QLabel(note)
        self.note.setWordWrap(True)
        btn = QPushButton("Save comparison as PNG...")
        btn.clicked.connect(self.save)
        bottom = QHBoxLayout()
        bottom.addWidget(self.note, 1)
        bottom.addWidget(btn)
        lay = QVBoxLayout(self)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.table)
        lay.addLayout(bottom)

    def fill(self, rows):
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, key in enumerate(["Method", "PSNR (dB)", "SSIM", "Parameter"]):
                item = QTableWidgetItem(row[key])
                if c > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(r, c, item)

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save comparison", self.default_name, "PNG image (*.png)")
        if path:
            self.canvas.figure.savefig(path, dpi=150, bbox_inches="tight")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image Restoration from Degraded and Noisy Images")
        self.resize(1500, 880)
        self.f = None
        self.timer = QTimer(self)                 
        self.timer.setSingleShot(True)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self.run)

        root = QWidget()
        self.setCentralWidget(root)
        lay = QHBoxLayout(root)
        lay.addWidget(self._build_controls(), 0)
        self.tabs = QTabWidget()
        self.tab_rest = ResultTab("The image is converted to grayscale, cropped to a centred square and resized to "
                                  "256x256. PSNR and SSIM are measured against that prepared image.",
                                  "restoration_comparison.png")
        self.tab_he = ResultTab("HE, CLAHE and sharpening are applied to the degraded image and to the Wiener result. "
                                "They improve contrast / edges visually but change the image on purpose, so PSNR/SSIM "
                                "go DOWN: they are enhancement methods, not restoration methods.",
                                "enhancement_comparison.png", table_height=300)
        self.tabs.addTab(self.tab_rest, "Restoration")
        self.tabs.addTab(self.tab_he, "Enhancement")
        lay.addWidget(self.tabs, 1)
        self.statusBar().showMessage("Open an image to start.")
        self._sync_sliders()

    def _build_controls(self):
        box = QGroupBox("Settings")
        box.setFixedWidth(310)
        v = QVBoxLayout(box)
        btn = QPushButton("Open image...")
        btn.clicked.connect(self.open_image)
        self.lbl_file = QLabel("No image loaded")
        self.lbl_file.setWordWrap(True)
        v.addWidget(btn)
        v.addWidget(self.lbl_file)

        v.addWidget(QLabel("Blur type"))
        self.cmb_blur = QComboBox()
        for k in BLUR_PRESETS:
            self.cmb_blur.addItem(k.capitalize(), k)
        v.addWidget(self.cmb_blur)

        v.addWidget(QLabel("Noise"))
        self.cmb_noise = QComboBox()
        for k in NOISES:
            self.cmb_noise.addItem(NOISE_LABELS[k], k)
        self.cmb_noise.setCurrentIndex(2)
        v.addWidget(self.cmb_noise)

        self.chk_auto = QCheckBox("Auto-tune K and eps")
        self.chk_auto.setChecked(True)
        self.chk_auto.setToolTip("Picks the best values using your original image as the reference.")
        v.addWidget(self.chk_auto)

        self.lbl_K = QLabel()
        self.sl_K = QSlider(Qt.Orientation.Horizontal)
        self.sl_K.setRange(-24, 0)                # log10(K) in steps of 0.25
        self.sl_K.setValue(int(round(np.log10(default_K('motion', 'medium')) * 4)))
        self.lbl_eps = QLabel()
        self.sl_eps = QSlider(Qt.Orientation.Horizontal)
        self.sl_eps.setRange(-16, 0)              # log10(eps) in steps of 0.25
        self.sl_eps.setValue(-4)
        for w in (self.lbl_K, self.sl_K, self.lbl_eps, self.sl_eps):
            v.addWidget(w)
        v.addStretch(1)

        self.cmb_blur.currentIndexChanged.connect(self._params_changed)
        self.cmb_noise.currentIndexChanged.connect(self._params_changed)
        self.chk_auto.toggled.connect(self._params_changed)
        self.sl_K.valueChanged.connect(self._slider_moved)
        self.sl_eps.valueChanged.connect(self._slider_moved)
        return box

    # ----- slider helpers
    def _sync_sliders(self):
        manual = not self.chk_auto.isChecked()
        for w in (self.lbl_K, self.sl_K, self.lbl_eps, self.sl_eps):
            w.setEnabled(manual)
        self.lbl_K.setText(f"Wiener K = {10 ** (self.sl_K.value() / 4):.3g}")
        self.lbl_eps.setText(f"Inverse threshold eps = {10 ** (self.sl_eps.value() / 4):.3g}")

    def _params_changed(self):
        if not self.chk_auto.isChecked():          # manual mode: start from the project's default K
            self.sl_K.blockSignals(True)
            k = default_K(self.cmb_blur.currentData(), self.cmb_noise.currentData())
            self.sl_K.setValue(int(round(np.log10(k) * 4)))
            self.sl_K.blockSignals(False)
        self._sync_sliders()
        self.timer.start()

    def _slider_moved(self):
        self._sync_sliders()
        self.timer.start()

    # ----- actions
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image", "",
                                              "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if path:
            self.load_path(path)

    def load_path(self, path):
        try:
            self.f = prepare(Image.open(path))
        except Exception as e:
            QMessageBox.critical(self, "Cannot open image", str(e))
            return
        self.lbl_file.setText(os.path.basename(path))
        self.run()

    def run(self):
        if self.f is None:
            return
        blur, noise = self.cmb_blur.currentData(), self.cmb_noise.currentData()
        auto = self.chk_auto.isChecked()
        K = None if auto else 10 ** (self.sl_K.value() / 4)
        eps = None if auto else 10 ** (self.sl_eps.value() / 4)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            g, psf = degrade(self.f, blur, noise)
            out = restore(self.f, g, psf, blur, noise, auto, K, eps)
            rows = metrics_table(self.f, out)
            draw_restoration(self.tab_rest.canvas.figure, self.f, out)
            draw_enhancement(self.tab_he.canvas.figure, self.f, out)
            self.tab_rest.canvas.draw()
            self.tab_he.canvas.draw()
            self.tab_rest.fill([r for r in rows if "+" not in r["Method"]])
            self.tab_he.fill([r for r in rows if r["Method"] in ("Degraded", "Wiener") or "+" in r["Method"]])
            self.statusBar().showMessage(f"{blur.capitalize()} blur | {NOISE_LABELS[noise]} | "
                                         f"{'auto-tuned' if auto else 'manual'} parameters")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
        finally:
            QApplication.restoreOverrideCursor()


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

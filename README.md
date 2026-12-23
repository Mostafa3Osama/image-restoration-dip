# Image Restoration from Degraded and Noisy Images

Digital Image Processing (DIP) course project, Suez Canal University.

The program takes any image, **degrades it** (blur + noise) and then **restores it** with several
methods, so the methods can be compared with PSNR and SSIM. Everything is shown in a desktop GUI built with PyQt6.

```
g = h * f + n        f: original image   h: blur (PSF)   n: noise   g: degraded image
```

## Features

- **Degradation:** motion blur or Gaussian blur, then Gaussian noise (low / medium / high) or salt & pepper noise.
- **Restoration:** inverse filter (naive and thresholded) and Wiener filter. `K` and `eps` can be tuned automatically or by hand.
- **Enhancement:** histogram equalization (HE), CLAHE and sharpening, applied to the degraded image and to the Wiener result.
- **Evaluation:** PSNR and SSIM for every result, a comparison table and histograms.
- **Export:** each tab can be saved as a PNG image.

## Libraries used

| Library | Used for | Used in |
|---|---|---|
| **NumPy** | Image arrays, 2-D FFT (blur, inverse and Wiener filters), random noise | all processing files, `gui.py` |
| **OpenCV** (`opencv-python`) | Motion-blur kernel (rotation), histogram equalization, CLAHE, sharpening filter | `blur.py`, `enhancement.py` |
| **scikit-image** | PSNR and SSIM metrics, image resizing | `gui.py`, `inverse.py`, `wiener.py` |
| **Matplotlib** | Result figures and histograms, embedded inside the PyQt6 window | `gui.py` |
| **Pillow** | Reading the uploaded image, fixing its orientation, converting it to grayscale | `gui.py` |
| **PyQt6** | The desktop GUI (window, tabs, tables, sliders, file dialogs) | `gui.py` |

Python standard library: `os`, `sys`. The full list is in `requirements.txt`.

## Project structure

| File | Stage | Content |
|---|---|---|
| `blur.py` | 1. Degradation | Gaussian / motion PSF, `psf_to_otf`, `apply_blur` |
| `noise.py` | 1. Degradation | Gaussian, salt & pepper and Poisson noise |
| `inverse.py` | 2. Restoration | Inverse filter (naive / threshold / radius), `best_eps` |
| `wiener.py` | 2. Restoration | Wiener filter, `best_K`, default `K` values |
| `enhancement.py` | 3. Enhancement | HE, CLAHE, sharpening |
| `gui.py` | 4. Evaluation and GUI | Image preparation, PSNR / SSIM, plots and the PyQt6 window |
| `requirements.txt` | | Python libraries to install |

All functions use the same contract: a grayscale `float` image in `[0, 1]` goes in, an image of the same shape comes out.

## How to run

Requires **Python 3.10 or newer**.

**1. Get the project**

```bash
git clone https://github.com/Mostafa3Osama/image-restoration-dip.git
cd image-restoration-dip
```
(or download the ZIP from GitHub and unzip it, then open a terminal inside the folder)

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate it**

```bash
.venv\Scripts\Activate.ps1        # Windows PowerShell
.venv\Scripts\activate.bat        # Windows cmd
source .venv/bin/activate         # Linux / macOS
```
You should see `(.venv)` at the start of the prompt. If PowerShell blocks the script, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**4. Install the libraries**

```bash
python -m pip install -r requirements.txt
```

**5. Start the program**

```bash
python gui.py
```

## How to use the GUI

1. Click **Open image...** and choose a PNG / JPG / BMP / TIFF / WebP image.
2. Choose the **Blur type** (Motion or Gaussian) and the **Noise** (none, Gaussian low / medium / high, salt & pepper).
3. Keep **Auto-tune K and eps** ticked for the best values, or untick it to move the two sliders by hand.
4. Read the results: the **Restoration** tab shows the original, the degraded image, the naive and thresholded inverse filters and the Wiener filter. The **Enhancement** tab shows HE, CLAHE and sharpening with their histograms.
5. Each tab has a table with PSNR and SSIM, and a **Save comparison as PNG...** button.

Everything updates by itself when you change a setting.

## Check the installed versions

```bash
python -c "import numpy, cv2, skimage, matplotlib, PIL, PyQt6.QtCore as q; print('numpy', numpy.__version__); print('opencv', cv2.__version__); print('scikit-image', skimage.__version__); print('matplotlib', matplotlib.__version__); print('pillow', PIL.__version__); print('PyQt6', q.PYQT_VERSION_STR)"
```

## Notes

- The image is converted to grayscale, cropped to a centred square and resized to 256x256. PSNR and SSIM are measured against that prepared image.
- *Auto-tune* picks the best `K` and `eps` using the original image as the reference, so the numbers are optimistic (a lab-study setting, not a blind restoration).
- The naive inverse filter is perfect without noise and collapses as soon as noise is added.
- HE, CLAHE and sharpening change the image on purpose, so PSNR / SSIM go down: they are enhancement methods, not restoration methods.

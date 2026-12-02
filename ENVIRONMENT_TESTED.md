# Tested Environment

## Application runtime

| Component | Tested version |
|---|---|
| Operating system | Windows 11, 64-bit |
| Python | 3.14.3 |
| Streamlit | 1.68.0 |
| NumPy | 2.4.6 |
| Pillow | 12.2.0 |
| PyTorch | 2.14.1+cu126 |
| Torchvision | 0.29.1+cu126 |
| CUDA wheel build | CUDA 12.6 |

## Important environment detail

The development environment used for project verification was created
with `--system-site-packages`. Streamlit was installed in the project
virtual environment, while NumPy, Pillow, PyTorch and Torchvision were
resolved from the base Python installation.

The project release does not include this virtual environment.

## Installation notes

1. Install Python 3.14 (64-bit) or another Python version supported by
   the selected PyTorch release.
2. Create a fresh virtual environment without system-site-packages.
3. Install the appropriate PyTorch and Torchvision builds for the
   machine using the official PyTorch installation selector:
   https://pytorch.org/get-started/locally/
4. Install the remaining application dependencies:

   `python -m pip install -r requirements.txt`

5. Start the application:

   `python -m streamlit run app.py`

## CUDA and CPU

The development environment used CUDA 12.6 PyTorch wheels.
A CUDA-capable NVIDIA GPU and a compatible NVIDIA driver are required
for GPU acceleration.

CPU-only execution may also be possible by installing compatible
CPU-only PyTorch and Torchvision builds. Performance will differ.

## Reproducibility scope

The versions above describe the environment used for project
verification. They do not imply that every operating system, Python
version, GPU, driver, or installation combination has been tested.

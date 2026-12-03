# Xray_Image_Diagnosis
# X-ray Image Diagnosis

A deep learning app that analyses chest X-ray images and predicts a diagnosis.
<!-- Edit the line above: say what your model detects, e.g. "Pneumonia vs Normal" or the list of diseases. -->

## Features
- Upload an X-ray image and get a prediction
- Trained deep learning model (`full_best.pt`)
- Training and experiment notebooks made in Google Colab

## Project Structure
```
xray_app/
├── notebooks/          # Colab notebooks (training and testing)
├── app.py              # Main app file (rename to match your file)
├── requirements.txt    # Python packages needed
└── README.md
```

## Model Weights
The trained model file `full_best.pt` (527 MB) is too large for GitHub.

1. Download it from: **[ADD YOUR LINK HERE]**
2. Put it in the main project folder (`xray_app/`).

## Installation
```bash
git clone https://github.com/ArnavNeekhra09/Xray_Image_Diagnosis.git
cd Xray_Image_Diagnosis
pip install -r requirements.txt
```

## Usage
```bash
python app.py
```
<!-- Change this to the command you actually use, e.g. "streamlit run app.py". -->

## Notebooks
| Notebook | Description |
|----------|-------------|
| `notebooks/NOTEBOOK_1.ipynb` | Model training |
| `notebooks/NOTEBOOK_2.ipynb` | Testing / evaluation |

You can open them in Google Colab or Jupyter.

## Dataset
<!-- Name the dataset you used and link to it, e.g. a Kaggle dataset. -->

## Results
<!-- Add accuracy or other scores, and screenshots if you have them. -->

## Disclaimer
This project is for learning and research only. It is not a medical device and must not be used for real medical diagnosis.

## Author
**Arnav Neekhra** – [GitHub](https://github.com/ArnavNeekhra09)
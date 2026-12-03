# Xray_Image_Diagnosis

A deep learning app that analyses chest X-ray images and predicts a diagnosis.

## Features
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
The trained model file `full_best.pt` (527 MB).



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

## Notebooks
| Notebook | Description |
|----------|-------------|
| `notebooks/Pretraining.ipynb` | Model training |
| `notebooks/Classification_Stages.ipynb` | Testing / evaluation |

Open them in Google Colab or Jupyter.

## Dataset
RSNA classification Data Set Link -> https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
Open-I Data Set Link -> https://openi.nlm.nih.gov/faq?download=true

## Results
![AUC-ROC curve](image-1.png)

## Disclaimer
This project is for learning and research only. It is not a medical device and must not be used for real medical diagnosis.

## Author
**Arnav Neekhra** – [GitHub](https://github.com/ArnavNeekhra09)

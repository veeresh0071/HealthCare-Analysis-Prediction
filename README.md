# Healthcare Analysis and Prediction

A machine learning-based healthcare analysis and prediction system that uses patient data to predict medical conditions. This project combines data analysis, model training, and a FastAPI-based REST API for predictions.

## Features

- **Data Analysis & Cleaning**: Comprehensive data cleaning and exploratory analysis of healthcare datasets
- **Machine Learning Model**: Trained model for predicting medical conditions based on patient attributes
- **FastAPI REST API**: RESTful API endpoints for making predictions
- **Web Interface**: HTML-based frontend for interacting with the API
- **Data Preprocessing**: Automated data cleaning and feature engineering

## Project Structure

```
Healthcare-Analysis-Prediction/
├── data cleaing and models.ipynb    # Jupyter notebook with data cleaning and model development
├── healthcare_dataset.csv           # Original healthcare dataset
├── healthcare_cleaned.csv           # Cleaned and processed dataset
├── train_model.py                   # Script to train the ML model
├── main.py                          # FastAPI application and API endpoints
├── run.py                           # Script to run the application
├── index.html                       # Frontend web interface
├── requirments.txt                  # Python dependencies
└── README.md                        # This file
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/veeresh0071/HealthCare-Analysis-Prediction.git
cd HealthCare-Analysis-Prediction
```

2. Install dependencies:
```bash
pip install -r requirments.txt
```

## Usage

### 1. Train the Model

First, train the machine learning model:

```bash
python train_model.py
```

This will:
- Load and preprocess the healthcare dataset
- Train a machine learning model
- Save the trained model as `healthcare_model.pkl`

### 2. Run the API Server

Start the FastAPI server:

```bash
python run.py
```

or use uvicorn directly:

```bash
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`

### 3. Access the Web Interface

Open your browser and navigate to:
```
http://localhost:8000
```

## API Endpoints

### Health Check
- **GET** `/health`
- Returns the server status

### Predictions
- **POST** `/predict`
- Accepts patient data and returns predicted medical condition
- Request body example:
```json
{
  "age": 45,
  "gender": "Male",
  "blood_type": "O+",
  "admission_type": "Emergency",
  "billing_amount": 5000.0,
  "insurance_provider": "BlueCross"
}
```

## Datasets

- **healthcare_dataset.csv**: Original healthcare dataset with patient information
- **healthcare_cleaned.csv**: Cleaned version after preprocessing and handling missing values

## Technologies Used

- **FastAPI**: Modern Python web framework for building APIs
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning library
- **Joblib**: Model serialization and deserialization
- **Uvicorn**: ASGI web server

## Development

For detailed data analysis and model development, see the Jupyter notebook:
```bash
jupyter notebook "data cleaing and models.ipynb"
```

## Disclaimer

⚠️ **Important**: This project is for educational and research purposes only. The predictions made by this model are not medical diagnoses and should not be used for actual healthcare decisions. Always consult with qualified healthcare professionals for medical advice.

## License

This project is open source and available for educational purposes.

## Author

Healthcare Analysis and Prediction Project

## Contributing

Contributions are welcome! Feel free to open issues and pull requests.

---

For more information or questions, please open an issue in the repository.

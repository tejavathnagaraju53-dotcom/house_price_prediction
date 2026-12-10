# UK House Price Prediction & Market Analytics

- **Student Name:** Nagaraju Tejavath
- **Student ID:** U2853924
- **Purpose:** Academic Supervisor Project Submission

A full-stack machine learning web application built with **Python (Flask)**, **Scikit-learn**, **Pandas**, and **Tailwind CSS** to estimate UK residential property prices in **UK Pounds (£)** and compare regression model performance.

---

## Installation Steps

1. **Navigate into the project folder:**
   ```bash
   cd house-price-prediction
   ```

2. **Create and activate a Python virtual environment:**
   - **Windows:**
     ```bash
     python -m venv venv
     venv\Scripts\activate
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install Tailwind CSS and build the stylesheet:**
   ```bash
   npm install
   npm run build:css
   ```

---

## Dataset Format Example

Place your CSV file at `data/uk_housing_data.csv` with the target column `price` and the six feature columns. If no CSV exists, `train_model.py` generates a sample UK dataset automatically.

```csv
location,property_type,bedrooms,bathrooms,floor_area,property_age,price
London,Semi-Detached,3,2,115.0,30,685000.00
Manchester,Terraced,3,1,92.5,55,248000.00
Birmingham,Detached,4,3,155.0,15,435000.00
Leeds,Flat,2,1,68.0,10,185000.00
Bristol,Semi-Detached,3,2,108.0,40,395000.00
Edinburgh,Detached,4,2,148.0,22,490000.00
```

---

## Training Command

```bash
python train_model.py
```

---

## Running the Flask App

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## GitHub Upload Commands

```bash
git init
git add .
git commit -m "Initial commit: UK House Price Prediction & Market Analytics (U2853924)"
git branch -M main
git remote add origin https://github.com/<your-username>/house-price-prediction.git
git push -u origin main
```

---

## Disclaimer

> **This is an academic model estimate and not a professional property valuation.**

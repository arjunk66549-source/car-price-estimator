CAR SELLING WEBSITE WITH AI/ML - SETUP GUIDE

1. Install Python 3.10 or newer.
2. Open this project folder in VS Code.
3. Open the VS Code terminal.
4. Create and activate a virtual environment (recommended):

   Windows:
   python -m venv .venv
   .venv\Scripts\activate

   macOS/Linux:
   python3 -m venv .venv
   source .venv/bin/activate

5. Install packages:

   pip install -r requirements.txt

6. Generate the trained model pickle file (if not already present):

   python train_model.py

   This creates:
   - car_price_model.pkl  (trained RandomForestRegressor pipeline)
   - model_metrics.json   (test MAE and model metadata)

7. Start the Flask backend and website:

   python app.py

8. Open the local backend URL in your browser:
   http://127.0.0.1:5000

   Prediction page:
   http://127.0.0.1:5000/predict

API ENDPOINTS
- GET  /               Home and car listings
- GET  /car/<id>       Car detail page
- GET  /predict        Car price prediction page
- POST /predict        JSON API endpoint (returns predicted_price, formatted_price, inputs, model_mae)
                       Also supports standard HTML form submissions as a fallback.
- GET  /health         Backend status and model load check
- GET  /about          Project explanation

SAMPLE POST /predict JSON REQUEST
{
  "brand": "Hyundai",
  "year": 2021,
  "km": 25000,
  "fuel": "Petrol",
  "transmission": "Manual",
  "owner": "First"
}

CORS
Flask-CORS is enabled on all routes so frontends running on another local port
(e.g. Live Server on http://127.0.0.1:5500 or Vite on http://localhost:5173)
can call http://127.0.0.1:5000/predict.

LOCAL PRODUCTION SERVER (WINDOWS)
Double-click start_server.bat, or run:

   .\.venv\Scripts\python.exe -m waitress --host=127.0.0.1 --port=5000 app:app

CLOUD DEPLOYMENT (RENDER / RAILWAY)
This folder is ready for cloud deployment with Procfile, render.yaml, and .gitignore.

Render (recommended):
1. Push this project folder to a GitHub repository.
2. Go to https://render.com -> New -> Blueprint (or Web Service).
3. Select your GitHub repository. Render reads render.yaml automatically:
   - Build Command: pip install -r requirements.txt && python train_model.py
   - Start Command: gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120
   - Health Check: /health
4. Click Deploy.

Railway:
1. Push this project folder to a GitHub repository.
2. Go to https://railway.app -> New Project -> Deploy from GitHub Repo.
3. Railway detects Procfile automatically. Set build command if needed:
   pip install -r requirements.txt && python train_model.py
4. Generate a public domain under Settings -> Networking.

IMPORTANT
The six listings and generated training dataset are demonstration data.
For a final-year project, replace create_demo_dataset() in train_model.py with
a genuine dataset, re-run train_model.py, and cite the dataset source in your report.
Do not publish sample listings as real vehicles or use unverified seller details.

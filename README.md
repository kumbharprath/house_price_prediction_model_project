# House Price MLOps Pipeline

A small end-to-end demonstration using GitHub Actions, MLflow, scikit-learn, and FastAPI.

## Workflow

1. Push changes to `data/`, `src/`, `requirements.txt`, or the workflow file on `main`, or run the workflow manually from **GitHub → Actions → House Price MLOps Pipeline → Run workflow**.
2. GitHub Actions trains Linear Regression, Decision Tree, and Random Forest models.
3. MLflow records parameters, metrics, and model artifacts for each run.
4. The script selects the model with the lowest test RMSE.
5. GitHub Actions publishes two downloadable artifacts:
   - `best-house-price-model`
   - `mlflow-experiments`
6. Download and extract the model artifact into the local `models/` folder, then run FastAPI.

## Local setup

Python 3.11 is recommended.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/train.py
```

## View MLflow locally

After running training:

```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000.

## GitHub setup

1. Create an empty GitHub repository.
2. Add its remote and push this project:

```bash
git init
git add .
git commit -m "Initial MLOps pipeline"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

3. Open the **Actions** tab and inspect the workflow run.
4. For manual execution, choose the workflow and click **Run workflow**.

## Deploy the downloaded model locally

Download the `best-house-price-model` artifact from a successful workflow run and extract both files into this repository's `models/` directory:

```text
models/
  best_model.joblib
  metadata.json
```

Install API dependencies and start the server:

```bash
pip install -r deployment/requirements.txt
uvicorn deployment.app:app --reload
```

Open http://127.0.0.1:8000/docs and test `POST /predict` with:

```json
{
  "area": 1500,
  "bedrooms": 3,
  "bathrooms": 2,
  "age": 5
}
```

## Important notes

- This is a learning/demo project using a small synthetic dataset; its metrics are not suitable for real property valuation.
- The GitHub-hosted runner and your local computer are separate environments. The workflow does not automatically push a model into your laptop. Download the model artifact and extract it locally for this demo.
- MLflow tracking data is stored on the GitHub runner during each run and uploaded as an artifact. It is not a persistent shared MLflow server or Model Registry.
- `workflow_dispatch` enables manual runs; `push.paths` limits automatic runs to relevant project changes.

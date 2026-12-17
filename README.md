# Fraud detection on mobile-money transactions

Detects account-drain fraud (a transfer followed by a cash-out) in PaySim-style data. XGBoost scores each
transaction, the decision threshold is chosen by **minimizing money lost** rather than maximizing accuracy,
and every prediction comes with SHAP-based reasons. Served through FastAPI, with a Streamlit demo.

## Architecture

```
OFFLINE (python -m src.train)
  PaySim CSV -> keep TRANSFER/CASH_OUT -> features -> time-based split (60/20/20 by step)
      -> train Logistic Regression (baseline) + XGBoost
      -> choose threshold on VALIDATION data (min cost) -> evaluate once on TEST data
      -> save models/model.joblib + models/metadata.json + reports/*.png

ONLINE
  Streamlit UI  ->  FastAPI POST /predict  ->  features.py -> XGBoost -> SHAP reasons
                                                   |
                          (optional) TradePulse Spring Boot service can call the same endpoint
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train                  # trains, prints a results table, saves model + charts
uvicorn api.main:app --reload        # API on http://localhost:8000  (docs at /docs)
streamlit run app/streamlit_app.py   # UI on http://localhost:8501  (start the API first)
pytest                               # 11 tests
```

With Docker: `python -m src.train && docker compose up --build` (API on :8000, UI on :8501).
Note: the Docker files were written to the standard pattern but not run in the environment this was built in.

## Use the real PaySim data

Without `data/paysim.csv` the code trains on **generated synthetic data** that mimics the PaySim schema, so the
project runs out of the box. To get results you can quote:

1. Download PaySim from Kaggle ("PaySim synthetic financial datasets for fraud detection", about 470 MB).
2. Save it as `data/paysim.csv`.
3. Run `python -m src.train`. Expect a few minutes on about 2.8 million in-scope rows.

Then re-read `models/metadata.json` and `reports/` and use those numbers on your resume, not the ones below.

## Results on real PaySim

Test set = steps 595-743, the last 20% of the timeline, never used for training or threshold selection
(51,286 rows, 1,654 frauds). False alarm cost = 5,000; a missed fraud costs its amount.

PaySim is simulated rather than real-world transaction data. The test set is 3.2% fraud (1,654 of 51,286 rows)
because it is built from a transaction stream dominated by legitimate activity and a small fraud population.

| Model | PR-AUC | Recall @ 90% precision | Recall | Precision | False alarms | Missed frauds | Loss cut vs approving all |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.999546 | 0.999395 | 0.995163 | 0.992762 | 12 | 8 | 98.435% |
| XGBoost | 1.000000 | 1.000000 | 1.000000 | 0.983353 | 28 | 0 | 99.9949% |

XGBoost clearly outperforms the logistic regression baseline, reaching perfect recall and 0 missed frauds on
the test set. It also cuts the simulated fraud loss by 99.9949% compared with approving every transaction.

Precision is high, while the cost-optimal threshold still leaves 28 false alarms. A missed fraud costs its
transaction amount and a false alarm costs 5,000, so changing `FALSE_ALARM_COST` in `src/config.py` moves the
threshold. See `reports/cost_curve.png`.

### Ablation: without post-transaction balance features

The ablation retrains without `newbalanceOrig`, `newbalanceDest`, `errorBalanceOrig`, `errorBalanceDest`,
`drainsAccount`, and `destUntouched`, so the model relies only on features available before or at transaction time.

| Model | PR-AUC | Recall @ 90% precision | Recall | Precision | False alarms | Missed frauds | Loss cut vs approving all |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.566880 | 0.004837 | 0.874244 | 0.225444 | 4,968 | 208 | 97.8108% |
| XGBoost | 0.973868 | 0.909915 | 0.977630 | 0.774796 | 470 | 37 | 99.7630% |

## API

`POST /predict`

```json
{"step": 3, "type": "TRANSFER", "amount": 450000, "oldbalanceOrg": 450000,
  "newbalanceOrig": 0, "oldbalanceDest": 0, "newbalanceDest": 0}
```

```json
{"fraud_probability": 0.9917, "decision": "flag", "threshold": 0.25, "in_scope": true, "note": null,
  "top_reasons": [{"feature": "drainsAccount", "value": 1.0, "impact": 2.762, "direction": "raises_risk",
                   "explanation": "Transaction empties the sender's account"}]}
```

Types other than TRANSFER and CASH_OUT are approved without scoring (`in_scope: false`), because PaySim contains no
fraud for them. `GET /health` reports the model's training time and data source. Median latency was about 9 ms
per request on one CPU, measured locally.

## Design choices worth explaining in an interview

- **Time-based split.** Train on the earliest hours, test on the latest. A random split leaks future patterns.
- **Threshold chosen on validation data**, then frozen for the test set, so the test metrics aren't tuned on.
- **Cost-based threshold.** `src/evaluate.py` finds the threshold that minimizes missed-fraud amount plus
  false-alarm cost, using cumulative sums so it stays fast on millions of rows.
- **Same feature code in training and serving** (`src/features.py`), which avoids train/serve skew.
- **Scope filter.** Only TRANSFER and CASH_OUT are modeled. This cuts the data by more than half and loses no fraud.
- **Fair baseline.** The logistic regression gets log-scaled inputs, so beating it means something.
- **Explanations.** XGBoost's built-in TreeSHAP (`pred_contribs`). A test checks that SHAP values plus the bias
  reproduce the model's output exactly.

## Limitations (say these yourself)

- PaySim is simulated. Real-data scores are usually near-perfect, which tells you the simulator's fraud rules are
  simple, not that the model would be this good on a real bank's data.
- The cost model uses assumed numbers (flat review cost, amount as loss). Real costs differ.
- The model sees a single transaction. It has no history per account, device or location.
- No monitoring or retraining. In production you would track drift and recalibrate the threshold.

## Resume bullets

> **Fraud Detection System** | Python, XGBoost, scikit-learn, FastAPI, Docker, Streamlit
> - Built an account-drain fraud detector on 51,286 PaySim test transactions (3.2% fraud) with a time-based train/validation/test split; XGBoost reached 1.000000 PR-AUC vs 0.999546 for a logistic regression baseline.
> - Chose the decision threshold by minimizing a cost function (missed fraud amount vs review cost), cutting simulated loss by 99.9949% against approving everything.
> - Served the model through a Dockerized FastAPI endpoint (9 ms median latency) returning per-transaction SHAP reasons, with a Streamlit demo and automated tests.

## Optional: call it from TradePulse (Spring Boot) - untested sketch

```java
@Service
public class FraudClient {
    private final WebClient client = WebClient.create("http://localhost:8000");

    public record FraudRequest(int step, String type, double amount, double oldbalanceOrg,
                               double newbalanceOrig, double oldbalanceDest, double newbalanceDest) {}
    public record FraudResponse(Double fraud_probability, String decision, boolean in_scope) {}

    public FraudResponse check(FraudRequest request) {
        return client.post().uri("/predict").bodyValue(request)
                .retrieve().bodyToMono(FraudResponse.class).block();
    }
}
```
Needs `spring-boot-starter-webflux`. This was written but not compiled or run.

## Project layout

```
src/config.py          costs, split sizes, paths          api/main.py             FastAPI service
src/generate_data.py   synthetic PaySim-style data        app/streamlit_app.py    demo UI
src/features.py        shared feature engineering          tests/                  features, cost logic, API, SHAP
src/evaluate.py        metrics + cost-based threshold      models/                 model.joblib, metadata.json
src/train.py           training pipeline                   reports/                PR curve, cost curve, importance
src/explain.py         SHAP reasons                        Dockerfile, docker-compose.yml
```

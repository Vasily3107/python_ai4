import huggingface_hub as hf
hf.login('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')

import torch
from safetensors.torch import save
import pandas as pd
import continuousintelligence as ci
import fastapi



app = fastapi.FastAPI()

def predict_stocks(filepath: str, horizons: int) -> dict[str, torch.Tensor]:
    if not filepath.endswith('.csv'): filepath += '.csv'
    df = pd.read_csv(filepath)
    features = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
    history = torch.tensor(df[features].T.values, dtype=torch.float32)
    model = ci.load_model('ContinuousIntelligence/ci-proto')
    prediction = model.forecast(history, horizon=horizons)
    return {'history': history, 'prediction': prediction, 'quantiles': model.quantiles}
    


@app.get('/')
def get_predictions(
    company: str,
    horizons: int
):
    if company not in ['AAPL', 'MSFT', 'NVDA']:
        raise fastapi.HTTPException(400, 'Available companies: AAPL, MSFT, NVDA')
    if horizons < 1:
        raise fastapi.HTTPException(400, 'Horizons can\'t be less than 1')

    tensors = save(predict_stocks(company, horizons))

    return fastapi.Response(content=tensors, media_type='application/octet-stream')

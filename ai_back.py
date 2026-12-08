import huggingface_hub as hf
hf.login('<TOKEN>')

import torch
from safetensors.torch import save
import pandas as pd
import continuousintelligence as ci
import fastapi
from fastapi.middleware.cors import CORSMiddleware
import io
import matplotlib.pyplot as plt
import matplotlib


matplotlib.use('Agg')
app = fastapi.FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=False,
    allow_methods=['*'],
    allow_headers=['*'],
)

def predict_stocks(filepath: str, horizons: int) -> dict[str, torch.Tensor]:
    if not filepath.endswith('.csv'): filepath += '.csv'
    df = pd.read_csv(filepath)
    features = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
    history = torch.tensor(df[features].T.values, dtype=torch.float32)
    model = ci.load_model('ContinuousIntelligence/ci-proto')
    prediction = model.forecast(history, horizon=horizons)
    fig = ci.plot_forecast(history, prediction, model.quantiles)
    features = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
    for i, f in enumerate(features):
        fig.axes[i].set_title(f, fontdict={'fontsize': 24})
    return fig
    


@app.get('/')
def get_predictions(
    company: str,
    horizons: int
):
    if company not in ['AAPL', 'MSFT', 'NVDA']:
        raise fastapi.HTTPException(400, 'Available companies: AAPL, MSFT, NVDA')
    if horizons < 1:
        raise fastapi.HTTPException(400, 'Horizons can\'t be less than 1')

    fig = predict_stocks(company, horizons)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)

    return fastapi.Response(content=buf.getvalue(), media_type='image/png')

import huggingface_hub as hf
hf.login('TOKENITO_RIGHT_HERE')

import torch
from safetensors.torch import save
import pandas as pd
import continuousintelligence as ci
import fastapi
from fastapi.middleware.cors import CORSMiddleware
import io
import matplotlib.pyplot as plt
import matplotlib
from sqlite3 import connect
from pydantic import BaseModel, Field


matplotlib.use('Agg')
app = fastapi.FastAPI()
DB = 'ai_db'
with connect(DB) as conn:
    c = conn.cursor()
    c.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        password TEXT,
        tokens_left INT)
    ''')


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
    

class User(BaseModel):
    name: str = Field(min_length=2, pattern='^[a-zA-Z0-9_]+$')
    password: str = Field(min_length=2, pattern='^[a-zA-Z0-9_]+$')

@app.post('/register')
def register(
    user: User,
):
    with connect(DB) as conn:
        c = conn.cursor()
        c.execute('SELECT id FROM users WHERE name = ?', (user.name,))
        res = c.fetchone()
        if res is not None:
            raise fastapi.HTTPException(400, 'User with this name already exists')
        c.execute('INSERT INTO users (name, password, tokens_left) VALUES (?, ?, ?)', (user.name, user.password, 3))
        c.execute('SELECT id FROM users WHERE name = ?', (user.name,))
        res = c.fetchone()
        id, tokens_left = res[0], res[-1]
    return {'id': id, 'tokens_left':tokens_left}

@app.post('/login')
def login(
    user: User,
):
    with connect(DB) as conn:
        c = conn.cursor()
        c.execute('SELECT * FROM users WHERE name = ? AND password = ?', (user.name, user.password))
        res = c.fetchone()
        if res is None:
            raise fastapi.HTTPException(404, 'Invalid name or password')
        id, tokens_left = res[0], res[-1]
    return {'id': id, 'tokens_left':tokens_left}

@app.get('/')
def get_predictions(
    company: str,
    horizons: int,
    user_id: int = -1
):
    if company not in ['AAPL', 'MSFT', 'NVDA']:
        raise fastapi.HTTPException(400, 'Available companies: AAPL, MSFT, NVDA')
    if horizons < 1:
        raise fastapi.HTTPException(400, 'Horizons can\'t be less than 1')

    if user_id > -1:
        with connect(DB) as conn:
            c = conn.cursor()
            c.execute('SELECT tokens_left FROM users WHERE id = ?', (user_id,))
            res = c.fetchone()
            if res is None:
                raise fastapi.HTTPException(400, 'No user')
            if res[0] < 1:
                raise fastapi.HTTPException(400, 'No more tokens')
            c.execute('UPDATE users SET tokens_left = ? WHERE id = ?', (res[0] - 1, user_id))

    fig = predict_stocks(company, horizons)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)

    return fastapi.Response(content=buf.getvalue(), media_type='image/png')

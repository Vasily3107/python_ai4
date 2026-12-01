import requests
import os
from safetensors.torch import load
import continuousintelligence as ci


def cls(): os.system('cls' if os.name == 'nt' else 'clear')
def wait(): input('\nPress "ENTER" to continue...')
def get_int_or_none(number_of: str, a: int = None, b: int = None) -> int | None:
    a = -float('inf') if a is None else a
    b =  float('inf') if b is None else b
    while True:
        q = input(f'Enter number of {number_of} (leave blank to return): ')
        if q == '': return None
        try:
            q = int(q)
        except:
            print(f'ERROR: Enter a valid integer in range [{a}, {b}]\n')
            continue
        if not a <= q <= b:
            print(f'ERROR: Enter a valid integer in range [{a}, {b}]\n')
            continue
        break
    print()
    return q


while True:
    cls()
    print('Main Menu: \n'
          ' 1 - AAPL Apple \n'
          ' 2 - MSFT Microsoft \n'
          ' 3 - NVDA Nvidia \n'
          ' 0 - Exit \n')

    match choice := input('Enter choice [1 / 2 / 3 / 0]: '):
        case '1': csv = 'AAPL'
        case '2': csv = 'MSFT'
        case '3': csv = 'NVDA'
        case '0':
            cls()
            exit()
        case _:
            print(f'\nERROR: invalid input: {choice}')
            wait()
            continue

    horizons = get_int_or_none('horizons', 1, 100)
    if horizons is None: continue
    
    cls()
    print('Waiting for API response...')
    res = requests.get(f'http://localhost:8000/?company={csv}&horizons={horizons}')
    tensors = load(res.content)
    fig = ci.plot_forecast(tensors['history'], tensors['prediction'], tensors['quantiles'])
    fig.show()

    cls()
    print('Figure generated')
    wait()



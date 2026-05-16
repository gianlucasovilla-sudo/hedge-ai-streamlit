# data/raw/ — Dati futures TurtleTrader

Metti qui i CSV scaricati da TurtleTrader (o qualsiasi fonte OHLCV+OI).

## Formato atteso

```
date,open,high,low,close,volume,open_interest
2010-01-04,70.15,71.02,69.80,70.89,125432,312450
2010-01-05,70.89,72.11,70.50,71.75,134210,315200
...
```

Un file per commodity. Esempi di nomi:
- `CL.csv`  — Crude Oil (NYMEX)
- `GC.csv`  — Gold (COMEX)
- `ZC.csv`  — Corn (CBOT)
- `ZW.csv`  — Wheat (CBOT)
- `NG.csv`  — Natural Gas (NYMEX)

## Varianti accettate

Il parser `validate_raw_df()` in `features.py` accetta:
- `datetime` al posto di `date`
- `settle` al posto di `close`
- `oi` o `openinterest` al posto di `open_interest`
- Intestazioni case-insensitive
- Separatore `,` o `;`

## Esegui il training

```bash
# Installa dipendenze
pip install -r requirements.txt

# Build transizioni + training completo
python run_train.py

# Solo build transitions.csv (nessun training)
python run_train.py --transitions-only

# Con walk-forward cross validation
python run_train.py --walk-forward
```

import json
import os

import numpy as np
import pandas as pd
import yfinance as yf

# ==============================================================================
# IBS DIARIO (aprox. de ATH Internal Bar Strength) | US500, US100, US30 y JP225
# Misma regla que la time machine y la validacion: se entra al cierre del dia si IBS < umbral
# y se sale al cierre del primer dia posterior con IBS > 0,5. Sin stop ni objetivo.
# Se ejecuta DESPUES del cierre de EEUU y recupera los dias que se hayan quedado sin procesar.
# ==============================================================================
CONFIG = {
    "indices": {"sp500": "^GSPC", "nasdaq100": "^NDX", "us30": "^DJI", "jp225": "^N225"},
    "umbral": {"sp500": 0.20, "nasdaq100": 0.10, "us30": 0.20, "jp225": 0.30},
    "ticker_yen": "USDJPY=X",     # yenes por dolar, para pasar el JP225 a USD
    "salida_ibs": 0.5,
    "atr_n": 20,
    "initial_capital": 100.0,     # Saldo inicial paper (USD)
    "riesgo_atr_pct": 0.02,       # un ATR(20) diario vale el 2% del saldo (la plantilla usa 100 USD fijos)
    "hora_dato_cerrado": (16, 30),  # hora de Nueva York a partir de la cual el dia se da por cerrado
    "state_file": "ibs_state.json",
    "log_file": "ibs_trades_log.csv",
    "costos_file": "costos.json",
}


def costos(nombre, cfg):
    with open(cfg["costos_file"], "r", encoding="utf-8") as f:
        c = json.load(f)[nombre]
    if c["swap_tipo"] != "dinero":
        raise ValueError(f"{nombre}: el swap no esta en dinero, no se como convertirlo.")
    return c


def load_state(cfg):
    if os.path.exists(cfg["state_file"]):
        with open(cfg["state_file"], "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    else:
        data = {}
    data.setdefault("balance", cfg["initial_capital"])
    data.setdefault("positions", {})
    data.setdefault("procesado", {})
    return data


def save_state(state, cfg):
    with open(cfg["state_file"], "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def append_closed_trade_csv(row, cfg):
    path = cfg["log_file"]
    pd.DataFrame([row]).to_csv(path, mode="a", index=False, header=not os.path.exists(path))


def descargar(ticker):
    d = yf.download(ticker, period="6mo", interval="1d", progress=False, auto_adjust=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    if d.empty:
        return None
    d = d.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    idx = pd.to_datetime(d.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    d.index = idx.normalize()
    return d.sort_index()


def indicadores(d, atr_n):
    d = d.copy()
    rango = d["high"] - d["low"]
    d["ibs"] = ((d["close"] - d["low"]) / rango).where(rango > 0)
    cierre_prev = d["close"].shift(1)
    tr = pd.concat([rango, (d["high"] - cierre_prev).abs(), (d["low"] - cierre_prev).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(atr_n).mean()
    return d


def paso_indice(nombre, d, estado, cfg, fx=None):
    # d: velas diarias CERRADAS con ibs y atr. Procesa los dias pendientes en orden.
    # fx: yenes por dolar (solo para indices en JPY); el tamano se fija con el cambio del dia de entrada
    # y el resultado se pasa a USD con el cambio del dia de salida (igual que la time machine).
    c = costos(nombre, cfg)
    umbral = cfg["umbral"][nombre]
    vp = c["tamano_contrato"]
    dia_triple = {"miercoles": 2, "viernes": 4}.get(c["swap_triple"], -1)
    en_usd = c["swap_divisa"] == "USD"
    tc = np.ones(len(d)) if fx is None else fx.reindex(d.index, method="ffill").bfill().to_numpy()
    pos = estado["positions"].get(nombre)
    for k, t in enumerate(d.index):
        clave = str(t.date())
        if clave < estado["start_date"] or clave <= estado["procesado"].get(nombre, ""):
            continue
        f = d.loc[t]
        if pos is not None:
            if f["ibs"] > cfg["salida_ibs"]:
                entrada_t = pd.Timestamp(pos["entrada_fecha"])
                en_pos = d.index[(d.index >= entrada_t) & (d.index < t)]
                noches = sum(3 if s.day_of_week == dia_triple else 1 for s in en_pos)
                bruto = pos["lotes"] * vp * (float(f["close"]) - pos["entrada"]) / tc[k]
                spread = pos["lotes"] * c["spread_puntos"] * vp / tc[k]
                comision = pos["lotes"] * 2 * c["comision_usd_lote_lado"]
                swap = pos["lotes"] * c["swap_largo"] * noches / (1 if en_usd else tc[k])
                neto = round(bruto - spread - comision + swap, 2)
                estado["balance"] = round(estado["balance"] + neto, 2)
                append_closed_trade_csv({
                    "indice": nombre, "entrada_fecha": pos["entrada_fecha"], "salida_fecha": clave,
                    "dias_op": len(en_pos), "ibs_entrada": round(pos["ibs"], 4), "ibs_salida": round(float(f["ibs"]), 4),
                    "entrada": pos["entrada"], "salida": float(f["close"]), "atr": pos["atr"], "lotes": round(pos["lotes"], 6),
                    "usd_por_atr": pos["usd_por_atr"], "bruto_usd": round(bruto, 2), "coste_spread_usd": round(spread, 2),
                    "swap_usd": round(swap, 2), "noches": noches, "neto_usd": neto, "balance_after": estado["balance"],
                }, cfg)
                print(f"  [CERRADA] {nombre} {pos['entrada_fecha']} -> {clave} | IBS salida {f['ibs']:.2f} | Neto: {neto:+.2f} USD | Saldo: ${estado['balance']:,.2f}")
                pos = None
        elif f["ibs"] < umbral and not np.isnan(f["atr"]):
            usd_por_atr = round(estado["balance"] * cfg["riesgo_atr_pct"], 2)
            pos = {"entrada_fecha": clave, "entrada": float(f["close"]), "atr": float(f["atr"]), "ibs": float(f["ibs"]),
                   "lotes": usd_por_atr * tc[k] / (float(f["atr"]) * vp), "usd_por_atr": usd_por_atr}
            print(f"  [ABIERTA] {nombre} {clave} | IBS {f['ibs']:.2f} < {umbral} | Entrada {pos['entrada']:.2f} | ATR {pos['atr']:.2f}")
        estado["procesado"][nombre] = clave
    if pos is None:
        estado["positions"].pop(nombre, None)
    else:
        estado["positions"][nombre] = pos


def run_cycle(cfg, ahora=None, datos=None):
    estado = load_state(cfg)
    if ahora is None:
        ahora = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    estado.setdefault("start_date", str(ahora.date()))
    h, m = cfg["hora_dato_cerrado"]
    print("=" * 78)
    print(f"IBS PAPER TRADER | Saldo: ${estado['balance']:,.2f} | NY: {ahora.strftime('%Y-%m-%d %H:%M')}")
    print("=" * 78)
    fx = None
    for nombre, ticker in cfg["indices"].items():
        c = costos(nombre, cfg)
        if c["swap_divisa"] != "USD" and fx is None:
            fx_df = datos["fx"] if datos is not None else descargar(cfg["ticker_yen"])
            fx = None if fx_df is None else fx_df["close"]
        d = datos[nombre] if datos is not None else descargar(ticker)
        if d is None or (c["swap_divisa"] != "USD" and fx is None):
            print(f"  {nombre:<9} sin datos en este momento (se procesara en la siguiente ejecucion).")
            continue
        d = indicadores(d, cfg["atr_n"])
        d = d[(d.index + pd.Timedelta(hours=h, minutes=m)) <= ahora]   # solo dias ya cerrados
        if d.empty:
            continue
        paso_indice(nombre, d, estado, cfg, None if c["swap_divisa"] == "USD" else fx)
        u = d.iloc[-1]
        est = "ABIERTA" if nombre in estado["positions"] else "SIN_POSICION"
        print(f"  {nombre:<9} ultimo dia {d.index[-1].date()} | IBS {u['ibs']:.2f} (umbral {cfg['umbral'][nombre]}) | {est}")
    save_state(estado, cfg)
    print("=" * 78)


if __name__ == "__main__":
    run_cycle(CONFIG)

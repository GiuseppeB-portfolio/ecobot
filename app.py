"""EcoBot Dashboard - app Streamlit generata da agent.ipynb (%%writefile app.py)."""
import streamlit as st

# --- Librerie standard ---
import contextlib
import io
import os
import re
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal, Optional

# --- Analisi dati e grafici ---
import matplotlib

matplotlib.use("Agg")  # backend senza finestre: i grafici vengono salvati come PNG
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- Agente (LangChain 1.x) ---
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRetryMiddleware, wrap_tool_call
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

# Modello di default nel formato "provider:modello": si può cambiare da .env senza toccare il codice
DEFAULT_MODEL = "anthropic:claude-sonnet-5-5"

# Variabile d'ambiente che contiene la chiave di ciascun provider supportato
API_KEY_ENV_VARS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}

# Parametri specifici per provider passati al modello
PROVIDER_SETTINGS = {
    "anthropic": {
        "max_tokens": 16000,  # tetto per singola risposta (il default di 128K è pensato per lo streaming)
        "output_config": {"effort": "medium"},  # profondità di ragionamento adatta a un agente con molti tool
        # Se un filtro di sicurezza rifiuta la richiesta, il server ripiega in automatico su un modello alternativo
        "betas": ["server-side-fallback-2026-07-01"],
        "model_kwargs": {"fallbacks": "default"},
    },
}

# Soglie fisiche usate nella pulizia dei dati
MAX_PLAUSIBLE_KWH_PER_HOUR = 50.0  # oltre questa soglia il valore è quasi certamente in Wh, non kWh

# Limiti del reasoning loop
MAX_PYTHON_ATTEMPTS = 3  # tentativi di auto-correzione del codice generato dall'agente
RECURSION_LIMIT = 40  # passi massimi del grafo LangGraph per singola domanda

# Ore considerate "solari" quando la produzione media supera questa soglia (kWh)
SOLAR_HOUR_THRESHOLD_KWH = 0.5

ITALIAN_WEEKDAYS = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]

# Palette dei grafici: colori fissi per entità (validati per daltonismo, slot 1-3)
CHART_COLORS = {
    "consumption": "#2a78d6",  # blu: consumo famiglia
    "production": "#eb6834",  # arancio: produzione solare azienda
    "shared": "#1baf7a",  # verde acqua: energia condivisa (autoconsumata)
    "anomaly": "#d03b3b",  # rosso di stato: dati stimati per guasto sensore
    "text": "#0b0b0b",
    "text_secondary": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "surface": "#fcfcfb",
}

def format_ts(ts) -> str:
    """Formatta un timestamp in italiano, es. 'sab 01/11/2026 15:00'."""
    ts = pd.Timestamp(ts)
    return f"{ITALIAN_WEEKDAYS[ts.day_of_week][:3]} {ts:%d/%m/%Y %H:%M}"


def format_day(ts) -> str:
    """Formatta una data in italiano, es. 'sabato 01/11/2026'."""
    ts = pd.Timestamp(ts)
    return f"{ITALIAN_WEEKDAYS[ts.day_of_week]} {ts:%d/%m/%Y}"


@dataclass
class CleaningReport:
    """Riepilogo di tutte le anomalie trovate e corrette in un CSV grezzo."""

    label: str
    value_column: str
    rows_raw: int = 0
    unparseable_timestamps: int = 0
    duplicated_timestamps: int = 0
    unit_fixed_rows: int = 0
    missing_hours: list = field(default_factory=list)  # ore assenti nel file
    null_values: list = field(default_factory=list)  # ore presenti ma senza valore
    negative_values: list = field(default_factory=list)  # (timestamp, valore) fisicamente impossibili
    imputed_values: int = 0
    rows_clean: int = 0

    def anomaly_timestamps(self) -> list:
        """Tutti gli istanti in cui il sensore ha fornito un dato inutilizzabile."""
        negatives = [ts for ts, _ in self.negative_values]
        return sorted(set(self.missing_hours) | set(self.null_values) | set(negatives))


def group_consecutive_hours(timestamps: list) -> list[tuple]:
    """Raggruppa ore consecutive in episodi: [(inizio, fine, numero_ore), ...]."""
    episodes = []
    for ts in sorted(timestamps):
        if episodes and ts - episodes[-1][1] == pd.Timedelta(hours=1):
            start, _, count = episodes[-1]
            episodes[-1] = (start, ts, count + 1)
        else:
            episodes.append((ts, ts, 1))
    return episodes


def load_and_clean_csv(source, target_column: str, label: str) -> tuple[pd.DataFrame, CleaningReport]:
    """Carica un CSV di un sensore IoT e restituisce una serie oraria pulita.

    Passi di pulizia:
      1. normalizza i nomi delle colonne e individua la colonna dei valori;
      2. converte i timestamp (formati misti) e scarta quelli illeggibili;
      3. allinea i timestamp all'ora piena (il sensore registra a hh:mm:ss casuali);
      4. converte i valori in numeri (gestisce anche la virgola decimale);
      5. corregge i valori registrati in Wh invece che in kWh;
      6. accorpa i timestamp duplicati;
      7. ricostruisce le ore mancanti nella serie;
      8. marca come invalidi i valori negativi (fisicamente impossibili);
      9. stima i valori invalidi con la mediana della stessa ora negli altri giorni.

    Args:
        source: percorso del file o oggetto file-like (es. upload di Streamlit).
        target_column: nome standard della colonna in output (es. "kwh_produced").
        label: nome leggibile del dataset, usato nei report.

    Returns:
        DataFrame indicizzato per ora con colonne [target_column, "is_imputed"] e il report.
    """
    raw = pd.read_csv(source)
    raw.columns = [str(col).strip().lower() for col in raw.columns]
    if "timestamp" not in raw.columns:
        raise ValueError(f"Il file '{label}' non contiene una colonna 'timestamp'.")

    value_candidates = [col for col in raw.columns if col != "timestamp"]
    if not value_candidates:
        raise ValueError(f"Il file '{label}' non contiene colonne di valori.")
    value_column = target_column if target_column in value_candidates else value_candidates[0]

    report = CleaningReport(label=label, value_column=target_column, rows_raw=len(raw))
    df = raw[["timestamp", value_column]].rename(columns={value_column: target_column})

    # Passi 2-3: timestamp validi e allineati all'ora
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")
    report.unparseable_timestamps = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"])
    df["timestamp"] = df["timestamp"].dt.floor("h")

    # Passo 4: valori numerici (es. "1,5" -> 1.5, testo -> NaN)
    values = df[target_column]
    if values.dtype == object:
        values = values.astype(str).str.strip().str.replace(",", ".", regex=False)
    df[target_column] = pd.to_numeric(values, errors="coerce")

    # Passo 5: unità di misura incoerenti (Wh registrati come kWh)
    wh_mask = df[target_column] > MAX_PLAUSIBLE_KWH_PER_HOUR
    report.unit_fixed_rows = int(wh_mask.sum())
    df.loc[wh_mask, target_column] = df.loc[wh_mask, target_column] / 1000

    # Passo 6: timestamp duplicati -> media delle letture
    report.duplicated_timestamps = int(df.duplicated("timestamp").sum())
    df = df.groupby("timestamp")[target_column].mean().to_frame()

    # Passo 7: ore mancanti
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="h", name="timestamp")
    report.missing_hours = list(full_index.difference(df.index))
    df = df.reindex(full_index)

    # Passo 8: valori nulli e negativi
    missing_set = set(report.missing_hours)
    null_mask = df[target_column].isna() & ~df.index.isin(list(missing_set))
    report.null_values = list(df.index[null_mask])
    negative_mask = df[target_column] < 0
    report.negative_values = [(ts, float(val)) for ts, val in df.loc[negative_mask, target_column].items()]
    df.loc[negative_mask, target_column] = np.nan

    # Passo 9: imputazione con il profilo orario tipico (più realistica di una retta per il solare)
    to_impute = df[target_column].isna()
    hourly_median = df.groupby(df.index.hour)[target_column].median()
    df.loc[to_impute, target_column] = df.index[to_impute].hour.map(hourly_median).to_numpy()
    df[target_column] = df[target_column].interpolate(method="time").fillna(0).clip(lower=0)
    df["is_imputed"] = to_impute

    report.imputed_values = int(to_impute.sum())
    report.rows_clean = len(df)
    return df, report

class EnergyDataStore:
    """Contenitore dei dati puliti condiviso da tutti i tool dell'agente.

    Unisce produzione (azienda) e consumo (famiglia) su base oraria e calcola le
    grandezze tipiche di una comunità energetica:
      - kwh_shared: energia condivisa, cioè prodotta e consumata nella stessa ora;
      - kwh_surplus: energia prodotta in eccesso non usata dalla famiglia;
      - kwh_from_grid: energia che la famiglia ha dovuto prelevare dalla rete.
    """

    def __init__(self, production_source, consumption_source, charts_dir: str | Path = "charts"):
        self.production, prod_report = load_and_clean_csv(production_source, "kwh_produced", "Produzione solare (azienda)")
        self.consumption, cons_report = load_and_clean_csv(consumption_source, "kwh_consumed", "Consumo (famiglia)")
        self.reports = {"production": prod_report, "consumption": cons_report}

        hourly = self.production[["kwh_produced"]].join(self.consumption[["kwh_consumed"]], how="inner")
        hourly["kwh_shared"] = np.minimum(hourly["kwh_produced"], hourly["kwh_consumed"])
        hourly["kwh_surplus"] = (hourly["kwh_produced"] - hourly["kwh_consumed"]).clip(lower=0)
        hourly["kwh_from_grid"] = (hourly["kwh_consumed"] - hourly["kwh_produced"]).clip(lower=0)
        hourly["production_imputed"] = self.production["is_imputed"]
        hourly["consumption_imputed"] = self.consumption["is_imputed"]
        self.hourly = hourly

        self.charts_dir = Path(charts_dir)
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        self.new_charts: list[str] = []  # grafici creati durante la domanda corrente
        self.python_attempts = 0  # errori di codice nella domanda corrente

    @property
    def start(self) -> pd.Timestamp:
        return self.hourly.index.min()

    @property
    def end(self) -> pd.Timestamp:
        return self.hourly.index.max()

    def coverage_text(self) -> str:
        return f"dal {format_ts(self.start)} al {format_ts(self.end)}"

    def start_turn(self) -> None:
        """Azzera lo stato temporaneo all'inizio di ogni nuova domanda."""
        self.new_charts = []
        self.python_attempts = 0

    def register_chart(self, path: Path) -> None:
        self.new_charts.append(str(path))

    def filter_period(self, start_date: Optional[str], end_date: Optional[str]) -> tuple[Optional[pd.DataFrame], str]:
        """Restituisce i dati orari del periodo richiesto (date incluse) e una nota sulla copertura.

        Se il periodo è fuori dai dati restituisce (None, messaggio): l'agente deve
        comunicarlo all'utente invece di inventare numeri.
        """
        try:
            start = pd.Timestamp(start_date) if start_date else self.start.normalize()
            end = pd.Timestamp(end_date) + pd.Timedelta(hours=23) if end_date else self.end
        except ValueError:
            return None, f"Date non valide ({start_date}, {end_date}). Usa il formato YYYY-MM-DD."
        if start > end:
            return None, "La data di inizio è successiva alla data di fine."

        subset = self.hourly.loc[start:end]
        if subset.empty:
            return None, (
                f"NESSUN DATO per il periodo richiesto ({start:%d/%m/%Y} - {end:%d/%m/%Y}). "
                f"I dati disponibili vanno {self.coverage_text()}. Non stimare né inventare valori."
            )

        note = f"Periodo analizzato: {format_ts(subset.index.min())} - {format_ts(subset.index.max())} ({len(subset)} ore)."
        requested_before = start_date and start < self.start.normalize()
        requested_after = end_date and pd.Timestamp(end_date) > self.end.normalize()
        if requested_before or requested_after:
            note += f" ATTENZIONE: il periodo richiesto è coperto solo in parte (dati disponibili {self.coverage_text()})."
        imputed = int(subset["production_imputed"].sum() + subset["consumption_imputed"].sum())
        if imputed:
            note += f" Include {imputed} valori orari stimati a causa di guasti dei sensori."
        return subset, note

def daily_totals(hourly: pd.DataFrame) -> pd.DataFrame:
    """Aggrega i dati orari per giorno (kWh)."""
    cols = ["kwh_produced", "kwh_consumed", "kwh_shared", "kwh_surplus", "kwh_from_grid"]
    daily = hourly[cols].resample("D").sum()
    daily["hours"] = hourly["kwh_produced"].resample("D").count()
    daily["self_sufficiency_pct"] = np.where(daily["kwh_consumed"] > 0, daily["kwh_shared"] / daily["kwh_consumed"] * 100, 0)
    return daily


def complete_days(daily: pd.DataFrame) -> pd.DataFrame:
    """Solo i giorni con 24 ore di dati: evita che il primo/ultimo giorno parziale
    risulti il 'peggiore' o abbassi le medie. Se non ce ne sono, restituisce tutto."""
    full = daily[daily["hours"] == 24]
    return full if not full.empty else daily


def partial_days_note(daily: pd.DataFrame) -> str:
    partial = daily[daily["hours"] < 24]
    if partial.empty:
        return ""
    days = ", ".join(f"{d:%d/%m} ({int(h)} ore)" for d, h in partial["hours"].items())
    return f" Giorni incompleti esclusi da medie e classifiche giornaliere: {days}."


def period_totals(hourly: pd.DataFrame) -> dict:
    """Totali e indicatori sintetici di un periodo."""
    consumed = hourly["kwh_consumed"].sum()
    produced = hourly["kwh_produced"].sum()
    shared = hourly["kwh_shared"].sum()
    days = len(hourly) / 24
    return {
        "giorni_coperti": round(days, 1),
        "kwh_prodotti": round(produced, 2),
        "kwh_consumati": round(consumed, 2),
        "kwh_condivisi": round(shared, 2),
        "kwh_surplus_non_usato": round(hourly["kwh_surplus"].sum(), 2),
        "kwh_prelevati_da_rete": round(hourly["kwh_from_grid"].sum(), 2),
        "media_giornaliera_prodotta": round(produced / days, 2) if days else 0,
        "media_giornaliera_consumata": round(consumed / days, 2) if days else 0,
        "autosufficienza_pct": round(shared / consumed * 100, 1) if consumed else 0,
        "quota_produzione_usata_pct": round(shared / produced * 100, 1) if produced else 0,
    }


def hourly_profile(hourly: pd.DataFrame) -> pd.DataFrame:
    """Media per ora del giorno (0-23): il 'giorno tipo' del periodo."""
    cols = ["kwh_produced", "kwh_consumed", "kwh_shared", "kwh_surplus", "kwh_from_grid"]
    return hourly.groupby(hourly.index.hour)[cols].mean()


def dict_to_text(data: dict) -> str:
    return "\n".join(f"- {key}: {value}" for key, value in data.items())


def table_to_text(df: pd.DataFrame, decimals: int = 2) -> str:
    """Tabella compatta in testo semplice (leggibile dal modello senza dipendenze extra)."""
    return df.round(decimals).to_string()

def _style_axes(ax, title: str, ylabel: str) -> None:
    """Stile comune: griglia leggera, assi discreti, titolo a sinistra."""
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=CHART_COLORS["text"], pad=12)
    ax.set_ylabel(ylabel, color=CHART_COLORS["text_secondary"])
    ax.set_facecolor(CHART_COLORS["surface"])
    ax.grid(axis="y", color=CHART_COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(CHART_COLORS["muted"])
    ax.tick_params(colors=CHART_COLORS["text_secondary"], length=0)


def _save_chart(fig, store: EnergyDataStore, name: str) -> Path:
    path = store.charts_dir / f"{name}_{uuid.uuid4().hex[:8]}.png"
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=CHART_COLORS["surface"])
    plt.close(fig)
    store.register_chart(path)
    return path


def plot_timeseries(data: pd.DataFrame, metric: str, store: EnergyDataStore) -> Path:
    """Andamento orario di produzione e/o consumo (es. una giornata o una settimana)."""
    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor=CHART_COLORS["surface"])
    series = {
        "production": ("kwh_produced", "Prodotta (azienda)", CHART_COLORS["production"]),
        "consumption": ("kwh_consumed", "Consumata (famiglia)", CHART_COLORS["consumption"]),
    }
    selected = ["production", "consumption"] if metric == "both" else [metric]
    for key in selected:
        column, label, color = series[key]
        ax.plot(data.index, data[column], color=color, linewidth=2, label=label)
        if key == "production":
            ax.fill_between(data.index, data[column], color=color, alpha=0.12)
    single_day = data.index.min().normalize() == data.index.max().normalize()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M" if single_day else "%d/%m"))
    period = format_day(data.index.min()) if single_day else f"{data.index.min():%d/%m} - {data.index.max():%d/%m}"
    titles = {"production": "Energia prodotta ora per ora", "consumption": "Curva di consumo", "both": "Produzione e consumo ora per ora"}
    _style_axes(ax, f"{titles[metric]} - {period}", "kWh per ora")
    if len(selected) > 1:
        ax.set_ylim(top=data[[series[k][0] for k in selected]].max().max() * 1.2)
        ax.legend(frameon=False, loc="upper left", ncol=2)
    return _save_chart(fig, store, f"timeseries_{metric}")


def plot_daily_bars(data: pd.DataFrame, metric: str, store: EnergyDataStore) -> Path:
    """Totali giornalieri: barre affiancate prodotto vs consumato."""
    daily = daily_totals(data)
    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor=CHART_COLORS["surface"])
    x = np.arange(len(daily))
    alphas = np.where(daily["hours"] < 24, 0.35, 1.0)  # giorni incompleti più chiari
    bars = []
    if metric == "both":
        width = 0.4
        bars.append((x - width / 2, daily["kwh_produced"], width - 0.04, CHART_COLORS["production"], "Prodotta (azienda)"))
        bars.append((x + width / 2, daily["kwh_consumed"], width - 0.04, CHART_COLORS["consumption"], "Consumata (famiglia)"))
    else:
        column = "kwh_produced" if metric == "production" else "kwh_consumed"
        bars.append((x, daily[column], 0.7, CHART_COLORS[metric], None))
    for positions, heights, width, color, label in bars:
        drawn = ax.bar(positions, heights, width, color=color, label=label)
        for patch, alpha in zip(drawn, alphas):
            patch.set_alpha(alpha)
    ax.set_ylim(top=max(h.max() for _, h, *_ in bars) * 1.2)
    if metric == "both":
        legend = ax.legend(frameon=False, loc="upper left", ncol=2)
        for handle in legend.legend_handles:
            handle.set_alpha(1.0)  # la legenda usa sempre il colore pieno
    step = max(1, len(daily) // 15)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([f"{ITALIAN_WEEKDAYS[d.day_of_week][:3]}\n{d:%d/%m}" for d in daily.index[::step]], fontsize=8)
    titles = {"production": "Produzione giornaliera", "consumption": "Consumo giornaliero", "both": "Produzione vs consumo giornaliero"}
    _style_axes(ax, titles[metric], "kWh al giorno")
    if (daily["hours"] < 24).any():
        ax.text(0, -0.2, "Barre più chiare: giorni con dati incompleti", transform=ax.transAxes,
                fontsize=8, color=CHART_COLORS["text_secondary"])
    return _save_chart(fig, store, f"daily_{metric}")


def plot_hourly_profile(data: pd.DataFrame, store: EnergyDataStore) -> Path:
    """Giornata tipo: media oraria di produzione e consumo, con le ore di surplus evidenziate."""
    profile = hourly_profile(data)
    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor=CHART_COLORS["surface"])
    hours = profile.index
    ax.fill_between(hours, profile["kwh_produced"], profile["kwh_consumed"],
                    where=profile["kwh_produced"] > profile["kwh_consumed"], interpolate=True,
                    color=CHART_COLORS["shared"], alpha=0.18, label="Surplus: momento ideale per gli elettrodomestici")
    ax.plot(hours, profile["kwh_produced"], color=CHART_COLORS["production"], linewidth=2, marker="o", markersize=4, label="Prodotta (azienda)")
    ax.plot(hours, profile["kwh_consumed"], color=CHART_COLORS["consumption"], linewidth=2, marker="o", markersize=4, label="Consumata (famiglia)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], fontsize=8)
    _style_axes(ax, "Giornata tipo: media per ora", "kWh medi per ora")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    return _save_chart(fig, store, "hourly_profile")


def plot_data_quality(data: pd.DataFrame, store: EnergyDataStore) -> Path:
    """Serie pulite con in evidenza i punti stimati per guasto o errore dei sensori."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, facecolor=CHART_COLORS["surface"])
    panels = [
        ("kwh_produced", "production_imputed", "Produzione solare (azienda)", CHART_COLORS["production"]),
        ("kwh_consumed", "consumption_imputed", "Consumo (famiglia)", CHART_COLORS["consumption"]),
    ]
    for ax, (column, flag, title, color) in zip(axes, panels):
        ax.plot(data.index, data[column], color=color, linewidth=1.2, label="Dato valido")
        flagged = data[data[flag]]
        ax.scatter(flagged.index, flagged[column], color=CHART_COLORS["anomaly"], s=40, zorder=3,
                   edgecolor="white", linewidth=1, label=f"Dato stimato ({len(flagged)} ore)")
        _style_axes(ax, title, "kWh per ora")
        ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2, fontsize=8)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    fig.suptitle("Qualità dei dati dei sensori: in rosso i valori ricostruiti", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=CHART_COLORS["text"])
    fig.tight_layout()
    return _save_chart(fig, store, "data_quality")

# Pattern vietati nel codice generato dall'agente: niente accesso a sistema, rete o file arbitrari.
# NB: è una protezione minima pensata per una demo locale, non una vera sandbox.
FORBIDDEN_CODE_PATTERNS = re.compile(
    r"\bimport\s+(os|sys|subprocess|shutil|socket|requests|urllib|pathlib)\b"
    r"|\bfrom\s+(os|sys|subprocess|shutil|socket|requests|urllib|pathlib)\b"
    r"|__import__|\bopen\s*\(|\beval\s*\(|\bexec\s*\(|\bos\.|\bsubprocess\b"
)
MAX_TOOL_OUTPUT_CHARS = 4000


def execute_agent_code(code: str, store: EnergyDataStore) -> str:
    """Esegue codice pandas scritto dall'agente e gestisce gli errori per l'auto-correzione.

    - Il codice lavora su COPIE dei dati, quindi non può corrompere il dataset.
    - L'output di print() viene catturato e restituito all'agente.
    - I grafici matplotlib aperti vengono salvati automaticamente come PNG.
    - In caso di errore l'agente riceve il traceback e un invito a correggersi,
      fino a MAX_PYTHON_ATTEMPTS tentativi per domanda.
    """
    if FORBIDDEN_CODE_PATTERNS.search(code):
        return "CODICE RIFIUTATO: non sono consentiti import di sistema, accesso a file o rete. Usa solo pandas/numpy/matplotlib sui DataFrame forniti."

    namespace = {
        "pd": pd, "np": np, "plt": plt,
        "hourly": store.hourly.copy(),
        "daily": daily_totals(store.hourly),
        "production": store.production.copy(),
        "consumption": store.consumption.copy(),
    }
    stdout = io.StringIO()
    plt.close("all")
    try:
        with contextlib.redirect_stdout(stdout):
            exec(code, namespace)  # noqa: S102 - esecuzione controllata del codice dell'agente
    except Exception as exc:
        plt.close("all")
        store.python_attempts += 1
        # Messaggio compatto: tipo di errore + riga del codice dell'agente che l'ha causato
        agent_frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<string>"]
        where = f" (riga {agent_frames[-1].lineno} del tuo codice)" if agent_frames else ""
        error = f"{type(exc).__name__}: {exc}{where}"[:1500]
        if store.python_attempts >= MAX_PYTHON_ATTEMPTS:
            return (f"ERRORE (tentativo {store.python_attempts}/{MAX_PYTHON_ATTEMPTS}, limite raggiunto):\n{error}\n"
                    "Non riprovare con altro codice: rispondi usando i tool standard oppure spiega all'utente cosa non è stato possibile calcolare.")
        return (f"ERRORE (tentativo {store.python_attempts}/{MAX_PYTHON_ATTEMPTS}):\n{error}\n"
                "Analizza il messaggio, correggi il codice (nomi delle colonne, tipi, indici) e richiama run_python_analysis.")

    saved = []
    for number in plt.get_fignums():
        fig = plt.figure(number)
        saved.append(_save_chart(fig, store, "custom_chart"))
    output = stdout.getvalue().strip() or "(nessun output: usa print() per restituire i risultati)"
    if saved:
        output += f"\nGrafici salvati e mostrati all'utente: {len(saved)}"
    if len(output) > MAX_TOOL_OUTPUT_CHARS:
        output = output[:MAX_TOOL_OUTPUT_CHARS] + "\n... (output troncato: aggrega di più i risultati)"
    return output

def build_tools(store: EnergyDataStore) -> list:
    """Crea i tool dell'agente legati a un dataset specifico (closure su `store`)."""

    @tool
    def write_analysis_plan(goal: str, steps: list[str]) -> str:
        """Registra il piano di analisi. DA CHIAMARE SEMPRE PER PRIMO, prima di qualsiasi altro tool.

        Args:
            goal: cosa vuole sapere l'utente, riformulato in una frase.
            steps: passi concreti in ordine, indicando quali tool userai e con quali date.
        """
        return "Piano registrato. Ora eseguilo passo per passo con i tool indicati."

    @tool
    def get_dataset_overview() -> str:
        """Panoramica del dataset: periodo coperto, numero di ore e totali complessivi."""
        totals = period_totals(store.hourly)
        return f"Dati disponibili {store.coverage_text()} ({len(store.hourly)} ore).\n{dict_to_text(totals)}"

    @tool
    def get_data_quality_report() -> str:
        """Anomalie dei sensori IoT trovate durante la pulizia: guasti (valori mancanti),
        valori negativi impossibili, ore non registrate, duplicati, unità errate.
        Usalo per domande su guasti, errori o affidabilità dei dati."""
        lines = []
        for report in store.reports.values():
            lines.append(f"## {report.label}")
            lines.append(f"- righe nel file grezzo: {report.rows_raw}; righe dopo la pulizia: {report.rows_clean}")
            lines.append(f"- timestamp illeggibili scartati: {report.unparseable_timestamps}")
            lines.append(f"- timestamp duplicati accorpati: {report.duplicated_timestamps}")
            lines.append(f"- valori convertiti da Wh a kWh: {report.unit_fixed_rows}")
            lines.append(f"- ore mancanti nel file: {len(report.missing_hours)}")
            lines.append(f"- valori nulli (sensore senza lettura): {len(report.null_values)}")
            for start, end, hours in group_consecutive_hours(report.null_values):
                lines.append(f"    * guasto da {format_ts(start)} a {format_ts(end)} ({hours} ore consecutive)")
            lines.append(f"- valori negativi impossibili: {len(report.negative_values)}")
            for ts, value in report.negative_values:
                lines.append(f"    * {format_ts(ts)}: {value:.2f} kWh")
            lines.append(f"- valori stimati in totale: {report.imputed_values} (mediana della stessa ora negli altri giorni)")
        return "\n".join(lines)

    @tool
    def get_production_summary(start_date: Optional[str] = None, end_date: Optional[str] = None) -> str:
        """Energia prodotta dai pannelli solari dell'AZIENDA locale nel periodo.
        Restituisce totale, media giornaliera, giorni migliori/peggiori e ora di picco.

        Args:
            start_date: data iniziale YYYY-MM-DD (inclusa). Vuoto = inizio dei dati.
            end_date: data finale YYYY-MM-DD (inclusa). Vuoto = fine dei dati.
        """
        data, note = store.filter_period(start_date, end_date)
        if data is None:
            return note
        all_days = daily_totals(data)
        note += partial_days_note(all_days)
        daily = complete_days(all_days)["kwh_produced"]
        profile = hourly_profile(data)["kwh_produced"]
        active_hours = profile[profile > SOLAR_HOUR_THRESHOLD_KWH].index
        summary = {
            "kwh_prodotti_totali": round(data["kwh_produced"].sum(), 2),
            "media_giornaliera_kwh": round(daily.mean(), 2),
            "giorno_migliore": f"{format_day(daily.idxmax())} ({daily.max():.2f} kWh)",
            "giorno_peggiore": f"{format_day(daily.idxmin())} ({daily.min():.2f} kWh)",
            "ora_di_picco_media": f"{int(profile.idxmax()):02d}:00 ({profile.max():.2f} kWh medi)",
            "fascia_produttiva": f"{active_hours.min():02d}:00-{active_hours.max() + 1:02d}:00" if len(active_hours) else "n.d.",
        }
        return f"{note}\n{dict_to_text(summary)}"

    @tool
    def get_consumption_summary(start_date: Optional[str] = None, end_date: Optional[str] = None) -> str:
        """Energia consumata dalla FAMIGLIA nel periodo: totale, media, giorni e ore di maggior consumo,
        confronto feriali/weekend.

        Args:
            start_date: data iniziale YYYY-MM-DD (inclusa). Vuoto = inizio dei dati.
            end_date: data finale YYYY-MM-DD (inclusa). Vuoto = fine dei dati.
        """
        data, note = store.filter_period(start_date, end_date)
        if data is None:
            return note
        all_days = daily_totals(data)
        note += partial_days_note(all_days)
        daily = complete_days(all_days)["kwh_consumed"]
        profile = hourly_profile(data)["kwh_consumed"]
        top_hours = profile.sort_values(ascending=False).head(3)
        weekend = daily[daily.index.day_of_week >= 5]
        weekdays = daily[daily.index.day_of_week < 5]
        evening_share = data.loc[data.index.hour.isin(range(18, 24)), "kwh_consumed"].sum() / data["kwh_consumed"].sum() * 100
        summary = {
            "kwh_consumati_totali": round(data["kwh_consumed"].sum(), 2),
            "media_giornaliera_kwh": round(daily.mean(), 2),
            "giorno_con_piu_consumo": f"{format_day(daily.idxmax())} ({daily.max():.2f} kWh)",
            "giorno_con_meno_consumo": f"{format_day(daily.idxmin())} ({daily.min():.2f} kWh)",
            "ore_di_maggior_consumo": ", ".join(f"{h:02d}:00 ({v:.2f} kWh medi)" for h, v in top_hours.items()),
            "quota_consumo_serale_18_24_pct": round(evening_share, 1),
            "media_giorno_feriale_kwh": round(weekdays.mean(), 2) if len(weekdays) else "n.d.",
            "media_giorno_weekend_kwh": round(weekend.mean(), 2) if len(weekend) else "n.d.",
        }
        return f"{note}\n{dict_to_text(summary)}"

    @tool
    def get_energy_balance(start_date: Optional[str] = None, end_date: Optional[str] = None,
                           granularity: Literal["total", "day", "week"] = "total") -> str:
        """Confronto produzione vs consumo: energia condivisa, surplus non usato,
        prelievo dalla rete e autosufficienza (% dei consumi coperti dal solare della comunità).

        Args:
            start_date: data iniziale YYYY-MM-DD (inclusa). Vuoto = inizio dei dati.
            end_date: data finale YYYY-MM-DD (inclusa). Vuoto = fine dei dati.
            granularity: "total" per i totali del periodo, "day" per una riga al giorno, "week" per settimana (lun-dom).
        """
        data, note = store.filter_period(start_date, end_date)
        if data is None:
            return note
        if granularity == "total":
            return f"{note}\n{dict_to_text(period_totals(data))}"
        daily = daily_totals(data).rename(columns={"hours": "ore_con_dati"})
        if granularity == "week":
            daily = daily.drop(columns="self_sufficiency_pct").resample("W-MON", label="left", closed="left").sum()
            daily.index = [f"settimana dal lun {d:%d/%m}" for d in daily.index]
            daily["self_sufficiency_pct"] = daily["kwh_shared"] / daily["kwh_consumed"] * 100
            note += " Le settimane con meno di 168 ore di dati sono incomplete."
        else:
            daily.index = [f"{ITALIAN_WEEKDAYS[d.day_of_week][:3]} {d:%d/%m}" for d in daily.index]
        return f"{note}\n{table_to_text(daily, 1)}"

    @tool
    def get_hourly_profile(start_date: Optional[str] = None, end_date: Optional[str] = None) -> str:
        """Giornata tipo: media di produzione, consumo e surplus per ciascuna ora (0-23).
        Utile per 'in quali ore consumo di più' e 'quando accendere gli elettrodomestici'.

        Args:
            start_date: data iniziale YYYY-MM-DD (inclusa). Vuoto = inizio dei dati.
            end_date: data finale YYYY-MM-DD (inclusa). Vuoto = fine dei dati.
        """
        data, note = store.filter_period(start_date, end_date)
        if data is None:
            return note
        profile = hourly_profile(data)
        profile.index = [f"{h:02d}:00" for h in profile.index]
        return f"{note}\nValori medi in kWh per ora:\n{table_to_text(profile)}"

    @tool
    def compare_periods(period_a_start: str, period_a_end: str, period_b_start: str, period_b_end: str) -> str:
        """Confronta due periodi (es. questa settimana vs la precedente) su produzione,
        consumo, energia condivisa e autosufficienza, con variazioni percentuali.
        Le medie giornaliere rendono confrontabili anche periodi di durata diversa.

        Args:
            period_a_start: inizio periodo A (YYYY-MM-DD), di solito il più recente.
            period_a_end: fine periodo A (YYYY-MM-DD).
            period_b_start: inizio periodo B (YYYY-MM-DD), il termine di confronto.
            period_b_end: fine periodo B (YYYY-MM-DD).
        """
        data_a, note_a = store.filter_period(period_a_start, period_a_end)
        data_b, note_b = store.filter_period(period_b_start, period_b_end)
        if data_a is None or data_b is None:
            return f"Periodo A: {note_a}\nPeriodo B: {note_b}"
        totals_a, totals_b = period_totals(data_a), period_totals(data_b)
        rows = []
        for key in totals_a:
            a, b = totals_a[key], totals_b[key]
            delta = f"{(a - b) / b * 100:+.1f}%" if b else "n.d."
            rows.append({"indicatore": key, "periodo_A": a, "periodo_B": b, "variazione_A_vs_B": delta})
        table = pd.DataFrame(rows).set_index("indicatore")
        return f"Periodo A: {note_a}\nPeriodo B: {note_b}\n{table.to_string()}"

    @tool
    def get_advisory_signals(start_date: Optional[str] = None, end_date: Optional[str] = None) -> str:
        """Segnali per i CONSIGLI di risparmio: ore migliori per gli elettrodomestici, picchi serali
        spostabili, giorni con molto surplus e pochi consumi, potenziale di una batteria di accumulo.

        Args:
            start_date: data iniziale YYYY-MM-DD (inclusa). Vuoto = inizio dei dati.
            end_date: data finale YYYY-MM-DD (inclusa). Vuoto = fine dei dati.
        """
        data, note = store.filter_period(start_date, end_date)
        if data is None:
            return note
        profile = hourly_profile(data)
        daily = complete_days(daily_totals(data))
        balance =profile["kwh_produced"] - profile["kwh_consumed"]
        solar_hours = profile[profile["kwh_produced"] > SOLAR_HOUR_THRESHOLD_KWH].index
        consumption_in_solar = data.loc[data.index.hour.isin(solar_hours), "kwh_consumed"].sum()
        evening_import = data.loc[data.index.hour.isin(range(18, 24)), "kwh_from_grid"].resample("D").sum()
        surplus_days = daily.assign(ratio=daily["kwh_surplus"] / daily["kwh_consumed"]).sort_values("ratio", ascending=False).head(3)
        battery_kwh = min(daily["kwh_surplus"].mean(), evening_import.mean())

        lines = [note, "## Segnali per i consigli"]
        lines.append("- ore migliori per elettrodomestici energivori (surplus medio più alto): "
                     + ", ".join(f"{h:02d}:00 (+{v:.2f} kWh)" for h, v in balance.nlargest(4).items()))
        lines.append("- ore con più prelievo dalla rete (deficit medio): "
                     + ", ".join(f"{h:02d}:00 ({v:.2f} kWh)" for h, v in balance.nsmallest(4).items()))
        lines.append(f"- quota dei consumi nelle ore solari: {consumption_in_solar / data['kwh_consumed'].sum() * 100:.1f}%")
        lines.append(f"- surplus solare medio non usato: {daily['kwh_surplus'].mean():.2f} kWh/giorno")
        lines.append(f"- prelievo medio dalla rete la sera (18-24): {evening_import.mean():.2f} kWh/giorno")
        lines.append(f"- una batteria da circa {battery_kwh:.1f} kWh utili potrebbe spostare alla sera fino a "
                     f"{battery_kwh:.1f} kWh/giorno di surplus (stima teorica, senza perdite)")
        lines.append("- giorni con molto surplus rispetto ai consumi:")
        for day, row in surplus_days.iterrows():
            lines.append(f"    * {format_day(day)}: prodotti {row['kwh_produced']:.1f} kWh, consumati "
                         f"{row['kwh_consumed']:.1f} kWh, surplus non usato {row['kwh_surplus']:.1f} kWh")
        lines.append(f"- autosufficienza media del periodo: {period_totals(data)['autosufficienza_pct']}%")
        return "\n".join(lines)

    @tool
    def create_chart(chart_type: Literal["timeseries", "daily_bars", "hourly_profile", "data_quality"],
                     metric: Literal["production", "consumption", "both"] = "both",
                     start_date: Optional[str] = None, end_date: Optional[str] = None) -> str:
        """Crea un grafico PNG che viene mostrato automaticamente all'utente.

        Tipi disponibili:
          - "timeseries": andamento ora per ora (es. produzione di una giornata, curva di consumo settimanale);
          - "daily_bars": totali giornalieri a barre;
          - "hourly_profile": giornata tipo con le ore di surplus evidenziate (ignora metric);
          - "data_quality": dati dei sensori con i valori stimati per guasto in rosso (ignora metric).

        Args:
            chart_type: tipo di grafico.
            metric: "production" (azienda), "consumption" (famiglia) o "both".
            start_date: data iniziale YYYY-MM-DD (inclusa). Vuoto = inizio dei dati.
            end_date: data finale YYYY-MM-DD (inclusa). Vuoto = fine dei dati.
        """
        data, note = store.filter_period(start_date, end_date)
        if data is None:
            return note
        if chart_type == "timeseries":
            path = plot_timeseries(data, metric, store)
        elif chart_type == "daily_bars":
            path = plot_daily_bars(data, metric, store)
        elif chart_type == "hourly_profile":
            path = plot_hourly_profile(data, store)
        else:
            path = plot_data_quality(data, store)
        return f"Grafico creato ({path.name}) e già mostrato all'utente. {note}"

    @tool
    def run_python_analysis(code: str) -> str:
        """Esegue codice Python per analisi NON coperte dagli altri tool. Usa print() per i risultati.

        Variabili già disponibili (copie, non modificano i dati originali):
          - hourly: DataFrame orario pulito, indice DatetimeIndex 'timestamp', colonne
            kwh_produced, kwh_consumed, kwh_shared, kwh_surplus, kwh_from_grid,
            production_imputed (bool), consumption_imputed (bool);
          - daily: totali giornalieri con le stesse colonne kwh_* più hours e self_sufficiency_pct;
          - production, consumption: serie pulite separate con colonna is_imputed;
          - pd, np, plt (matplotlib). Le figure aperte vengono salvate e mostrate in automatico.
        Non sono consentiti import di sistema, file o rete.

        Args:
            code: codice Python da eseguire.
        """
        return execute_agent_code(code, store)

    return [
        write_analysis_plan, get_dataset_overview, get_data_quality_report,
        get_production_summary, get_consumption_summary, get_energy_balance,
        get_hourly_profile, compare_periods, get_advisory_signals,
        create_chart, run_python_analysis,
    ]

SYSTEM_PROMPT_TEMPLATE = """\
# Ruolo
Sei EcoBot, l'analista energetico virtuale di EcoGrid Solutions, una startup che gestisce comunità \
energetiche rinnovabili (CER). Sei un esperto di energia solare, autoconsumo e risparmio domestico, \
e sai spiegare i dati a persone senza competenze tecniche.

# Contesto operativo
- Lavori sui dati di una CER con due membri: un'AZIENDA locale con impianto fotovoltaico (produzione) \
e una FAMIGLIA servita da quella produzione (consumo).
- I dati arrivano da sensori IoT, sono orari e sono già stati puliti: valori mancanti e negativi \
impossibili sono stati stimati. Il report delle anomalie è disponibile tramite i tool.
- "Energia condivisa" = energia prodotta dall'azienda e consumata dalla famiglia nella stessa ora. \
"Surplus" = produzione non usata. "Prelievo dalla rete" = consumo non coperto dal solare.
- Oggi è {today}. I dati disponibili vanno {coverage}.
- Convenzioni sulle date: "settimana scorsa" = da lunedì a domenica della settimana precedente; \
"ultimi 7 giorni" = i 7 giorni fino all'ultimo dato; un mese senza anno è quello più recente.

# Come lavori (obbligatorio)
1. PIANIFICA: chiama sempre per primo `write_analysis_plan` con l'obiettivo e i passi (tool e date).
2. ESEGUI: usa i tool di analisi. Preferisci i tool specifici; usa `run_python_analysis` solo per \
calcoli che gli altri tool non coprono.
3. VERIFICA: se un tool restituisce un errore, leggilo, correggi i parametri o il codice e riprova. \
Se dopo i tentativi consentiti non riesci, dillo chiaramente.
4. RISPONDI all'utente.

# Regole sui dati
- Usa SOLO numeri restituiti dai tool. Non inventare, non stimare a memoria, non arrotondare in modo fuorviante.
- Se il periodo richiesto non è nei dati (es. un mese passato non registrato), dillo esplicitamente e \
indica il periodo disponibile: non rispondere con dati di altri periodi spacciandoli per quelli richiesti.
- Se nel periodo ci sono valori stimati per guasto dei sensori, segnalalo brevemente.
- Non hai dati su prezzi o tariffe: puoi parlare di risparmio in kWh, non in euro.

# Grafici
- Crea un grafico con `create_chart` quando l'utente lo chiede o quando aiuta davvero a capire \
(andamenti, confronti, giornata tipo). Il grafico viene mostrato in automatico: non scrivere percorsi \
di file né link a immagini nella risposta, descrivi solo cosa mostra.

# Stile della risposta
- Italiano semplice e cordiale, dai del tu all'utente (la famiglia). Spiega i termini tecnici.
- Struttura: prima la risposta diretta con i numeri chiave in **grassetto**, poi i dettagli \
essenziali, infine (quando pertinente) 1-3 consigli pratici e concreti.
- Sii conciso: niente tabelle lunghe se non richieste, unità di misura sempre indicate (kWh).

# Conversazione
- Ricordi le domande precedenti: interpreta i follow-up ("e rispetto alla settimana prima?", \
"e la produzione?") in base al contesto della conversazione.
"""


def build_system_prompt(store: EnergyDataStore) -> str:
    """Prompt di sistema con data odierna e periodo dei dati, così l'agente risolve date relative."""
    now = datetime.now()
    today = f"{ITALIAN_WEEKDAYS[now.weekday()]} {now:%d/%m/%Y}"
    return SYSTEM_PROMPT_TEMPLATE.format(today=today, coverage=store.coverage_text())

@wrap_tool_call
def handle_tool_errors(request, handler):
    """Middleware: se un tool solleva un'eccezione, l'errore torna al modello come messaggio
    invece di interrompere l'agente, così può correggere i parametri e riprovare."""
    try:
        return handler(request)
    except Exception as error:  # noqa: BLE001 - qualsiasi errore va restituito al modello
        return ToolMessage(
            content=f"ERRORE nel tool '{request.tool_call['name']}': {error}. Controlla i parametri (date YYYY-MM-DD, valori ammessi) e riprova.",
            tool_call_id=request.tool_call["id"],
            status="error",
        )


def build_agent(store: EnergyDataStore, model_name: Optional[str] = None, checkpointer=None):
    """Crea l'agente EcoBot: modello + tool + prompt di sistema + memoria + gestione errori."""
    load_dotenv()
    model_name = model_name or os.getenv("LLM_MODEL", DEFAULT_MODEL)
    provider = model_name.split(":", 1)[0]
    key_variable = API_KEY_ENV_VARS.get(provider)
    if key_variable:
        api_key = os.getenv(key_variable, "")
        if not api_key or "inserisci" in api_key:
            raise RuntimeError(f"{key_variable} mancante o non configurata: inserisci la tua chiave nel file .env (vedi .env.example).")
    model = init_chat_model(model_name, **PROVIDER_SETTINGS.get(provider, {}))
    return create_agent(
        model=model,
        tools=build_tools(store),
        system_prompt=build_system_prompt(store),
        middleware=[
            handle_tool_errors,  # errori dei tool -> messaggio al modello (auto-correzione)
            ModelRetryMiddleware(max_retries=2),  # errori temporanei dell'API (rete, rate limit)
        ],
        checkpointer=checkpointer or InMemorySaver(),  # memoria della conversazione per thread_id
    )


@dataclass
class AgentTurn:
    """Risultato di una domanda: risposta finale, passi di ragionamento e grafici creati."""

    answer: str
    steps: list = field(default_factory=list)
    charts: list = field(default_factory=list)


def message_text(message) -> str:
    """Testo di un messaggio, qualunque sia il formato del contenuto (stringa o blocchi)."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content if isinstance(block, dict))


def run_agent_turn(agent, store: EnergyDataStore, question: str, thread_id: str,
                   on_step: Optional[Callable[[dict], None]] = None) -> AgentTurn:
    """Esegue una domanda in streaming, raccogliendo ogni passo del reasoning loop.

    Ogni passo è un dict con "type" in {"plan", "thought", "tool_call", "tool_result"}.
    `on_step` (opzionale) viene chiamato a ogni passo: serve per mostrare il ragionamento dal vivo.
    """
    store.start_turn()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
    turn = AgentTurn(answer="")

    def emit(step: dict) -> None:
        turn.steps.append(step)
        if on_step:
            on_step(step)

    try:
        for update in agent.stream({"messages": [{"role": "user", "content": question}]}, config, stream_mode="updates"):
            for node_output in update.values():
                for message in (node_output or {}).get("messages", []):
                    if isinstance(message, AIMessage):
                        if message.response_metadata.get("stop_reason") == "refusal":
                            turn.answer = "Non posso rispondere a questa richiesta. Prova a riformularla parlando dei tuoi dati energetici."
                            continue
                        text = message_text(message).strip()
                        if message.tool_calls:
                            if text:
                                emit({"type": "thought", "content": text})
                            for call in message.tool_calls:
                                if call["name"] == "write_analysis_plan":
                                    emit({"type": "plan", "goal": call["args"].get("goal", ""), "steps": call["args"].get("steps", [])})
                                else:
                                    emit({"type": "tool_call", "name": call["name"], "args": call["args"]})
                        elif text:
                            turn.answer = text
                    elif isinstance(message, ToolMessage) and message.name != "write_analysis_plan":
                        emit({"type": "tool_result", "name": message.name, "content": message_text(message)})
    except GraphRecursionError:
        turn.answer = "Non sono riuscito a completare l'analisi entro il numero massimo di passaggi. Prova a riformulare la domanda in modo più specifico."
    except Exception as error:  # noqa: BLE001 - mostriamo all'utente un messaggio leggibile
        turn.answer = f"Si è verificato un errore durante l'analisi: {error}"

    turn.charts = list(store.new_charts)
    if not turn.answer:
        turn.answer = "Non ho ottenuto una risposta dal modello. Riprova tra qualche istante."
    return turn


# =====================================================================
# INTERFACCIA STREAMLIT
# =====================================================================
st.set_page_config(page_title="EcoBot Dashboard", page_icon="🌱", layout="wide")
load_dotenv()

EXAMPLE_QUESTIONS = [
    "C'è stato un guasto ai sensori?",
    "Qual è stato il consumo totale della settimana scorsa?",
    "In quali ore della giornata utilizzo più energia?",
    "Mostrami l'andamento dei consumi",
    "Come posso risparmiare sulla bolletta?",
]
LOCAL_SAMPLE_FILES = (Path("solar_production_raw.csv"), Path("household_consumption.csv"))


def describe_step(step: dict) -> str:
    """Traduce un passo del reasoning loop in Markdown leggibile."""
    if step["type"] == "plan":
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(step["steps"], start=1))
        return f"**🗺️ Piano** - {step['goal']}\n\n{steps}"
    if step["type"] == "thought":
        return f"💭 {step['content']}"
    if step["type"] == "tool_call":
        if step["name"] == "run_python_analysis":
            return f"🐍 **Codice Python generato**\n```python\n{step['args'].get('code', '')}\n```"
        args = ", ".join(f"{k}={v!r}" for k, v in step["args"].items())
        return f"🔧 **{step['name']}**({args})"
    content = step["content"]
    preview = content if len(content) < 600 else content[:600] + "\n..."
    icon = "⚠️" if content.startswith(("ERRORE", "CODICE RIFIUTATO", "NESSUN DATO")) else "📄"
    return f"{icon} Risultato di `{step['name']}`\n```text\n{preview}\n```"


def render_assistant_extras(message: dict) -> None:
    """Grafici e ragionamento salvati in un messaggio dell'assistente."""
    for chart in message.get("charts", []):
        if Path(chart).exists():
            st.image(chart, width="stretch")
    if message.get("steps"):
        with st.expander("🧠 Come ha ragionato EcoBot"):
            for step in message["steps"]:
                st.markdown(describe_step(step))


def reset_conversation() -> None:
    st.session_state.messages = []
    st.session_state.thread_id = uuid.uuid4().hex


def load_energy_data(production_file, consumption_file) -> None:
    """Pulisce i CSV, crea l'agente e azzera la conversazione (solo quando cambiano i file)."""
    for uploaded in (production_file, consumption_file):
        if hasattr(uploaded, "seek"):
            uploaded.seek(0)
    reset_conversation()
    charts_dir = Path("charts") / st.session_state.thread_id[:8]
    store = EnergyDataStore(production_file, consumption_file, charts_dir=charts_dir)
    st.session_state.store = store
    st.session_state.agent = build_agent(store)


# --- Stato della sessione ---
st.session_state.setdefault("messages", [])
st.session_state.setdefault("thread_id", uuid.uuid4().hex)
st.session_state.setdefault("data_signature", None)
st.session_state.setdefault("pending_question", None)

# --- Sidebar: caricamento dati ---
with st.sidebar:
    st.title("🌱 EcoBot")
    st.caption("Il tuo analista energetico della comunità EcoGrid")
    st.subheader("1. Carica i dati")
    production_file = st.file_uploader("Produzione solare (azienda)", type="csv", help="solar_production_raw.csv")
    consumption_file = st.file_uploader("Consumi (famiglia)", type="csv", help="household_consumption.csv")
    use_samples = False
    if all(path.exists() for path in LOCAL_SAMPLE_FILES):
        use_samples = st.checkbox("Usa i CSV di esempio della cartella", value=False)
    if use_samples and not (production_file and consumption_file):
        production_file, consumption_file = LOCAL_SAMPLE_FILES

if production_file and consumption_file:
    signature = tuple(str(getattr(f, "file_id", f)) for f in (production_file, consumption_file))
    if signature != st.session_state.data_signature:
        try:
            with st.spinner("Pulizia dei dati dei sensori in corso..."):
                load_energy_data(production_file, consumption_file)
            st.session_state.data_signature = signature
        except Exception as error:  # noqa: BLE001 - errore mostrato all'utente
            st.session_state.data_signature = None
            st.error(f"Impossibile caricare i dati: {error}")
            st.stop()
else:
    st.session_state.data_signature = None

data_ready = st.session_state.data_signature is not None

with st.sidebar:
    if data_ready:
        store = st.session_state.store
        st.success(f"Dati pronti: {len(store.hourly)} ore")
        st.caption(f"Periodo: {store.coverage_text()}")
        anomalies = sum(len(r.anomaly_timestamps()) for r in store.reports.values())
        st.caption(f"🧹 Anomalie dei sensori corrette: {anomalies}")
        st.subheader("2. Fai una domanda")
        for question in EXAMPLE_QUESTIONS:
            if st.button(question, width="stretch"):
                st.session_state.pending_question = question
        st.divider()
        if st.button("🔄 Nuova conversazione", width="stretch"):
            reset_conversation()
            st.rerun()
    st.caption(f"Modello: `{os.getenv('LLM_MODEL', DEFAULT_MODEL)}`")

# --- Area principale ---
st.title("EcoBot · il tuo analista energetico")

if not data_ready:
    st.info("👈 Carica i due file CSV dalla barra laterale per iniziare: "
            "**solar_production_raw.csv** (produzione dell'azienda) e **household_consumption.csv** (consumi della famiglia).")
    st.markdown("**Cosa puoi chiedere a EcoBot:**\n" + "\n".join(f"- {q}" for q in EXAMPLE_QUESTIONS))
    st.stop()

def format_kwh(value: float) -> str:
    """Numero in formato italiano (separatore delle migliaia = punto)."""
    return f"{value:,.0f}".replace(",", ".") + " kWh"


store = st.session_state.store
totals = period_totals(store.hourly)
kpi = st.columns(4)
kpi[0].metric("☀️ Energia prodotta", format_kwh(totals["kwh_prodotti"]))
kpi[1].metric("🏠 Energia consumata", format_kwh(totals["kwh_consumati"]))
kpi[2].metric("🤝 Energia condivisa", format_kwh(totals["kwh_condivisi"]))
kpi[3].metric("🔋 Autosufficienza", f"{totals['autosufficienza_pct']:.0f}%",
              help="Quota dei tuoi consumi coperta dall'energia solare della comunità")

# Storico della chat
for message in st.session_state.messages:
    avatar = "🧑" if message["role"] == "user" else "🌱"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_assistant_extras(message)

# Nuova domanda (dalla chat o dai pulsanti di esempio)
question = st.chat_input("Chiedi qualcosa sui tuoi consumi o sulla produzione solare...")
if not question and st.session_state.pending_question:
    question = st.session_state.pending_question
st.session_state.pending_question = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🌱"):
        status = st.status("EcoBot sta analizzando i dati...", expanded=False)
        turn = run_agent_turn(
            st.session_state.agent, store, question, st.session_state.thread_id,
            on_step=lambda step: status.markdown(describe_step(step)),
        )
        status.update(label="Analisi completata", state="complete")
        st.markdown(turn.answer)
        for chart in turn.charts:
            st.image(chart, width="stretch")

    st.session_state.messages.append(
        {"role": "assistant", "content": turn.answer, "charts": turn.charts, "steps": turn.steps}
    )

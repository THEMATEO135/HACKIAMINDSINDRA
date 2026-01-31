import os
import sys
import json
import pandas as pd
import numpy as np
from datetime import datetime

# Path del proyecto
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared.config.settings import DATA_PATH


def main():
    print("=== Fase 2 (Simple): Anomalias y Patrones ===")
    data_file = os.path.join(DATA_PATH, "uptc_energy_data_full.csv")
    if not os.path.exists(data_file):
        raise FileNotFoundError("No se encontro el dataset. Ejecuta generate_data.py")

    df = pd.read_csv(data_file, parse_dates=["timestamp"])

    # Patrones por sector (hora pico)
    peak_hours = (
        df.groupby(["sector", "hora"])["consumo_kwh"].mean()
          .reset_index()
          .sort_values(["sector", "consumo_kwh"], ascending=[True, False])
          .groupby("sector").head(1)
          .rename(columns={"hora": "hora_pico", "consumo_kwh": "consumo_promedio"})
    )

    # Anomalias simples (z-score > 2)
    df_stats = df.groupby(["sede", "sector"])["consumo_kwh"].agg(["mean", "std"]).reset_index()
    df = df.merge(df_stats, on=["sede", "sector"], how="left")
    df["z"] = (df["consumo_kwh"] - df["mean"]) / (df["std"] + 1e-6)
    anomalies = df[df["z"] > 2].copy()
    anomalies["tipo"] = "PICO_ANOMALO"
    anomalies["descripcion"] = "Consumo > 2 desviaciones estandar"

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out_dir = os.path.join(project_root, "fase2_deteccion_anomalias")
    os.makedirs(out_dir, exist_ok=True)

    anomalies_file = os.path.join(out_dir, "simple_anomalies.csv")
    peak_file = os.path.join(out_dir, "simple_peak_hours.csv")

    anomalies[[
        "timestamp",
        "sede",
        "sector",
        "consumo_kwh",
        "z",
        "tipo",
        "descripcion"
    ]].to_csv(anomalies_file, index=False)

    peak_hours.to_csv(peak_file, index=False)

    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_anomalias": int(len(anomalies)),
        "archivos": {
            "anomalias": anomalies_file,
            "horas_pico": peak_file
        }
    }

    summary_file = os.path.join(out_dir, "simple_anomalies_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Anomalias y patrones guardados en:", out_dir)


if __name__ == "__main__":
    main()

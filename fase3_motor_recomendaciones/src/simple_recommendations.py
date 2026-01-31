import os
import sys
import json
import pandas as pd
from datetime import datetime

# Path del proyecto
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared.config.settings import COSTO_KWH_COP, FACTOR_EMISION_CO2

RULES = {
    "PICO_ANOMALO": {
        "titulo": "Pico de consumo anomalo",
        "acciones": [
            "Revisar equipos electricos",
            "Verificar mantenimiento preventivo",
            "Reducir cargas en horas no criticas"
        ],
        "ahorro_pct": 0.15
    }
}


def main():
    print("=== Fase 3 (Simple): Recomendaciones ===")
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    anomalies_file = os.path.join(project_root, "fase2_deteccion_anomalias", "simple_anomalies.csv")

    if not os.path.exists(anomalies_file):
        raise FileNotFoundError("No se encontraron anomalias simples. Ejecuta fase2 primero.")

    anomalies = pd.read_csv(anomalies_file, parse_dates=["timestamp"])
    recs = []

    for _, row in anomalies.iterrows():
        rule = RULES.get(row["tipo"], RULES["PICO_ANOMALO"])
        exceso = max(0, float(row["consumo_kwh"]) * 0.3)
        ahorro_kwh = exceso * rule["ahorro_pct"] * 30
        ahorro_co2 = ahorro_kwh * FACTOR_EMISION_CO2
        ahorro_cop = ahorro_kwh * COSTO_KWH_COP

        recs.append({
            "timestamp": row["timestamp"],
            "sede": row["sede"],
            "sector": row["sector"],
            "titulo": rule["titulo"],
            "descripcion": row.get("descripcion", "") ,
            "acciones": " | ".join(rule["acciones"]),
            "ahorro_kwh_mes": round(ahorro_kwh, 2),
            "ahorro_co2_kg": round(ahorro_co2, 2),
            "ahorro_cop": round(ahorro_cop, 0)
        })

    recs_df = pd.DataFrame(recs)

    out_dir = os.path.join(project_root, "fase3_motor_recomendaciones")
    os.makedirs(out_dir, exist_ok=True)

    recs_file = os.path.join(out_dir, "simple_recommendations.csv")
    recs_df.to_csv(recs_file, index=False)

    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_recomendaciones": int(len(recs_df)),
        "ahorro_kwh_mes": float(recs_df["ahorro_kwh_mes"].sum()) if len(recs_df) else 0,
        "ahorro_co2_kg": float(recs_df["ahorro_co2_kg"].sum()) if len(recs_df) else 0,
        "ahorro_cop": float(recs_df["ahorro_cop"].sum()) if len(recs_df) else 0
    }

    summary_file = os.path.join(out_dir, "simple_recommendations_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Recomendaciones guardadas en:", out_dir)


if __name__ == "__main__":
    main()

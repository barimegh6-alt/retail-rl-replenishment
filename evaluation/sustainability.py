import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT_ROOT))
DATA_FILE=PROJECT_ROOT/"data"/"processed"/"rl_dataset.csv"
OUT=PROJECT_ROOT/"evaluation"/"sustainability"
OUT.mkdir(parents=True,exist_ok=True)
RESULTS=OUT/"sustainability_results.csv"
SUMMARY=OUT/"sustainability_summary.csv"

from evaluation.business_kpis import MODEL_CONFIG, evaluate_series

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--carbon-factor",type=float,default=1.0,
                    help="kg CO2e per overstock unit; explicit proxy assumption")
    a=ap.parse_args()
    if not np.isfinite(a.carbon_factor) or a.carbon_factor<0:
        raise ValueError("carbon factor must be non-negative and finite")

    print("="*78)
    print("PROJECT 20 - SUSTAINABILITY EVALUATION")
    print("="*78)
    print(f"Using disposal carbon factor: {a.carbon_factor:.6f} kg CO2e / overstock unit")
    print("NOTE: replace this explicit proxy with the official/source-backed factor if supplied.")

    df=pd.read_csv(DATA_FILE)
    df["date"]=pd.to_datetime(df["date"])
    test=df[df["split"].astype(str).str.lower()=="test"].copy()
    models={}
    for policy,cfg in MODEL_CONFIG.items():
        if cfg["file"].exists():
            print(f"Loading {policy}...")
            models[policy]=PPO.load(cfg["file"])
            print(f"{policy} loaded successfully.")

    results=[]
    for sid in sorted(test["series_id"].dropna().unique()):
        s=test[test["series_id"]==sid].sort_values("date").reset_index(drop=True)
        for policy,init,max_order,hc,sc,oc in [
            ("no_order",20,100,.10,2,.50),
            ("fixed_order",20,100,.10,2,.50),
            ("s_S",20,100,.10,2,.50)]:
            results.append(evaluate_series(s,policy,init,max_order,hc,sc,oc))
        for policy,cfg in MODEL_CONFIG.items():
            if policy in models:
                results.append(evaluate_series(
                    s,policy,cfg["initial_inventory"],cfg["max_order"],
                    cfg["holding_cost"],cfg["stockout_cost"],cfg["ordering_cost"],
                    models[policy]))

    r=pd.DataFrame(results)
    if r.empty: raise RuntimeError("No results produced.")

    r["disposal_carbon_factor_kgco2e_per_unit"]=a.carbon_factor
    r["estimated_disposal_co2e_kg"]=r["overstock_inventory_units"]*a.carbon_factor
    r["overstock_rate"]=r["overstock_inventory_units"]/r["total_demand"].replace(0,np.nan)
    r["overstock_rate"]=r["overstock_rate"].fillna(0)
    r["stockout_consequence"]=r["stockout_cost"]
    r["disposal_co2e_per_demand_unit"]=(
        r["estimated_disposal_co2e_kg"]/r["total_demand"].replace(0,np.nan)
    ).fillna(0)

    s=(r.groupby("policy",as_index=False).agg(
        total_demand=("total_demand","mean"),
        overstock_inventory_units=("overstock_inventory_units","mean"),
        overstock_rate=("overstock_rate","mean"),
        estimated_disposal_co2e_kg=("estimated_disposal_co2e_kg","mean"),
        disposal_co2e_per_demand_unit=("disposal_co2e_per_demand_unit","mean"),
        total_stockout_units=("total_stockout_units","mean"),
        stockout_rate=("stockout_rate","mean"),
        stockout_consequence=("stockout_consequence","mean"),
        fill_rate=("fill_rate","mean"),
        average_inventory=("average_inventory","mean"),
        total_ordered=("total_ordered","mean"),
        total_profit=("total_profit","mean")))
    s["disposal_carbon_factor_kgco2e_per_unit"]=a.carbon_factor

    b=s[s.policy=="s_S"]
    if b.empty: raise RuntimeError("(s,S) baseline missing.")
    bc=float(b.iloc[0].estimated_disposal_co2e_kg)
    bo=float(b.iloc[0].overstock_inventory_units)
    bs=float(b.iloc[0].total_stockout_units)
    s["co2e_change_vs_s_S_percent"]=np.where(
        bc!=0,(s.estimated_disposal_co2e_kg-bc)/abs(bc)*100,0)
    s["overstock_change_vs_s_S_percent"]=np.where(
        bo!=0,(s.overstock_inventory_units-bo)/abs(bo)*100,0)
    s["stockout_units_change_vs_s_S_percent"]=np.where(
        bs!=0,(s.total_stockout_units-bs)/abs(bs)*100,0)
    s["lower_disposal_co2e_than_s_S"]=s.estimated_disposal_co2e_kg<bc

    r.to_csv(RESULTS,index=False)
    s.to_csv(SUMMARY,index=False)

    print("\n"+"="*78)
    print("SUSTAINABILITY SUMMARY")
    print("="*78)
    cols=["policy","overstock_inventory_units","overstock_rate",
          "estimated_disposal_co2e_kg","total_stockout_units",
          "stockout_rate","stockout_consequence","fill_rate",
          "average_inventory","co2e_change_vs_s_S_percent",
          "lower_disposal_co2e_than_s_S"]
    print(s[cols].to_string(index=False))
    print("\nSaved:")
    print(RESULTS)
    print(SUMMARY)
    print("\nOverstock is the existing inventory-overhang proxy (ending inventory).")
    print("CO2e = overstock units x disposal carbon factor.")
    print("The factor is an explicit assumption, not a measured dataset value.")

if __name__=="__main__":
    main()

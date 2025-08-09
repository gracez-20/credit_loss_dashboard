import os
import numpy as np
import pandas as pd

np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "portfolio_simulated.csv")
OUTPUT_XLSX = os.path.join(BASE_DIR, "outputs", "ecl_results.xlsx")

N = 10000  # number of loans

industries = [
    "Technology", "Media", "Telecom", "Manufacturing",
    "Retail", "Healthcare", "Energy", "Logistics"
]
collateral_types = ["Real Estate", "Equipment", "Inventory", "Receivables", "Unsecured"]

# ---- 1) Simulate portfolio ----
def simulate_portfolio(n=N):
    loan_id = np.arange(1, n+1)
    industry = np.random.choice(industries, size=n, p=[0.18,0.08,0.09,0.16,0.14,0.14,0.11,0.10])
    collateral = np.random.choice(collateral_types, size=n, p=[0.35,0.18,0.10,0.20,0.17])
    # Exposure at Default (EAD) in CAD thousands, skewed distribution
    ead = np.random.lognormal(mean=6.5, sigma=0.7, size=n) / 1000
    ead = np.clip(ead, 0.05, 5.0) * 1_000_000  # clamp to [50k, 5M]
    # Base PD by industry (annualized)
    industry_pd = {
        "Technology": 0.015, "Media": 0.02, "Telecom": 0.018, "Manufacturing": 0.022,
        "Retail": 0.03, "Healthcare": 0.012, "Energy": 0.028, "Logistics": 0.02
    }
    pd_base = np.array([industry_pd[i] for i in industry])
    pd_base = np.clip(pd_base * np.random.normal(1.0, 0.3, size=n), 0.002, 0.25)

    # LGD baseline by collateral
    collateral_lgd = {
        "Real Estate": 0.35, "Equipment": 0.45, "Inventory": 0.55, "Receivables": 0.5, "Unsecured": 0.65
    }
    lgd_base = np.array([collateral_lgd[c] for c in collateral])
    lgd_base = np.clip(lgd_base * np.random.normal(1.0, 0.15, size=n), 0.1, 0.95)

    df = pd.DataFrame({
        "loan_id": loan_id,
        "industry": industry,
        "collateral": collateral,
        "EAD": ead,        # in CAD
        "PD_base": pd_base,
        "LGD_base": lgd_base,
    })
    return df

# ---- 2) ECL calc ----
def calc_ecl(df, pd_col, lgd_col, tag):
    out = df.copy()
    out["ECL"] = out["EAD"] * out[pd_col] * out[lgd_col]
    out["scenario"] = tag
    return out

# ---- 3) Scenarios ----
def apply_scenarios(df):
    base = calc_ecl(df, "PD_base", "LGD_base", "Base")

    def scen(df, k_pd, add_lgd, name):
        tmp = df.copy()
        tmp["PD_s"]  = np.clip(tmp["PD_base"] * k_pd, 0, 1)
        tmp["LGD_s"] = np.clip(tmp["LGD_base"] + add_lgd, 0, 1)
        return calc_ecl(tmp, "PD_s", "LGD_s", name)

    stress  = scen(df, 1.8, +0.15, "Stress")     
    opt     = scen(df, 0.8, -0.10, "Optimistic") 
    
    all_df = pd.concat([base, stress, opt], ignore_index=True)
    return all_df

# ---- 4) Sensitivity grid ----
def sensitivity_grid(df, pd_shifts=np.arange(-0.2, 0.55, 0.05), lgd_shifts=np.arange(-0.2, 0.35, 0.05)):
    records = []
    for d_pd in pd_shifts:
        for d_lgd in lgd_shifts:
            tmp = df.copy()
            tmp_pd = np.clip(tmp["PD_base"] * (1 + d_pd), 0, 1)
            tmp_lgd = np.clip(tmp["LGD_base"] * (1 + d_lgd), 0, 1)
            ecl = (tmp["EAD"] * tmp_pd * tmp_lgd).sum()
            records.append({"pd_shift": d_pd, "lgd_shift": d_lgd, "total_ECL": ecl})
    sens = pd.DataFrame.from_records(records)
    return sens

# ---- 5) Aggregations for Excel ----
def make_pivots(all_df):
    piv_industry = (all_df
                    .groupby(["scenario", "industry"], as_index=False)
                    .agg(total_EAD=("EAD", "sum"),
                         avg_PD=("PD_base", "mean"),
                         avg_LGD=("LGD_base", "mean"),
                         total_ECL=("ECL", "sum")))
    piv_collateral = (all_df
                      .groupby(["scenario", "collateral"], as_index=False)
                      .agg(total_EAD=("EAD", "sum"),
                           avg_PD=("PD_base", "mean"),
                           avg_LGD=("LGD_base", "mean"),
                           total_ECL=("ECL", "sum")))
    summary = (all_df
               .groupby(["scenario"], as_index=False)
               .agg(total_EAD=("EAD", "sum"),
                    total_ECL=("ECL", "sum")))
    summary["ECL_rate"] = summary["total_ECL"] / summary["total_EAD"]
    return summary, piv_industry, piv_collateral

def main():
    df = simulate_portfolio()
    df.to_csv(DATA_PATH, index=False)

    all_df = apply_scenarios(df)
    sens = sensitivity_grid(df)

    summary, piv_industry, piv_collateral = make_pivots(all_df)

    with pd.ExcelWriter(OUTPUT_XLSX, engine="xlsxwriter") as wb:
        df.to_excel(wb, sheet_name="Portfolio", index=False)
        all_df.to_excel(wb, sheet_name="All_Scenarios_Raw", index=False)
        summary.to_excel(wb, sheet_name="Summary", index=False)
        piv_industry.to_excel(wb, sheet_name="By_Industry", index=False)
        piv_collateral.to_excel(wb, sheet_name="By_Collateral", index=False)
        sens.to_excel(wb, sheet_name="Sensitivity", index=False)
    print("Generated:", DATA_PATH, "and", OUTPUT_XLSX)

if __name__ == "__main__":
    main()
import pandas as pd
df = pd.read_csv('/Users/khanhcao/Documents/Science/School materials/Advanced Optimization/project/cvss/nvd_cve_records.csv',

low_memory=False)
print("Số dòng, số cột ban đầu:", df.shape)

cvss_cols = [
"cvss_v31_base_score",
"cvss_v31_attack_vector", "cvss_v31_attack_complexity",
"cvss_v31_privileges_required", "cvss_v31_user_interaction", "cvss_v31_scope",
"cvss_v31_confidentiality_impact", "cvss_v31_integrity_impact",
"cvss_v31_availability_impact",
"cvss_v31_source",
"cvss_v31_type",
"cvss_v31_exploitability_score",
"cvss_v31_impact_score",
"best_cvss_version",
"best_cvss_base_score",
"best_cvss_base_severity",
"mentions_rce"
]


df_clean = df.dropna(subset=cvss_cols)
print("Số dòng sau khi lọc:", df_clean.shape)

keep_cols = ["cve_id", "published_year"] + cvss_cols + ["epss_score", "kev_is_known_exploited"]
df_clean = df_clean[keep_cols]

df_clean.to_csv("/Users/khanhcao/Documents/Science/School materials/Advanced Optimization/project/cvss_final_clean.csv", index=False, encoding="utf-8")

print(df_clean.isnull().sum())

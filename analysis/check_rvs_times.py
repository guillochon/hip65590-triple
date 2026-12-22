"""Is obs_time_rv barycentric? Compare it with the photometric (barycentric) and astrometric times of the same transits."""
import pandas as pd
from common import DATA
a = pd.concat([pd.read_csv(DATA/"gaia"/f"epoch_parameters_rvs_{k}.csv")[["transit_id", "obs_time_rv", "obs_time_bary_corr"]] for k in ("single", "double")]).drop_duplicates("transit_id")
g = pd.read_csv(DATA/"gaia"/"epoch_photometry.csv")[["transit_id", "g_obs_time"]]
e = pd.read_csv(DATA/"gaia"/"epoch_astrometry.csv")[["transit_id", "obs_time_bary_corr"]].rename(columns={"obs_time_bary_corr": "bc_astro"})
m = a.merge(g, on="transit_id").merge(e, on="transit_id")
m["dt_s"] = (m.obs_time_rv - m.g_obs_time)*86400
m["bc_s"] = m.obs_time_bary_corr/1e9; m["bc_astro_s"] = m.bc_astro/1e9
print(m[["obs_time_rv", "dt_s", "bc_s", "bc_astro_s"]].round(3).to_string())

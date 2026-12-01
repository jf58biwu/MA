
from analysis import compute_decade_category_stats
from data_import import load_metadata_with_texts
from config import OUT_DIR, BASE_DATA_DIR
texts_with_meta_df = load_metadata_with_texts()
out_dir = OUT_DIR / "statistics"
STRATEGY_NAME = "10y"
print(texts_with_meta_df.columns)
stats = compute_decade_category_stats(texts_with_meta_df, category_col="genre",strategy=STRATEGY_NAME, out_dir=out_dir)


# from latex import export_params_table
# from utils import load_params
# out_dir = OUT_DIR / "implementation"
# p = load_params(BASE_DATA_DIR/"raw"/"params.yaml")
# export_params_table(BASE_DATA_DIR/"raw"/"params.yaml", out_dir)


import pandas as pd
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', None)

fn_full = 'dense_pref3c_inspection/dense_pref3c_params_full.csv'
fn_alt = 'dense_pref3c_inspection/dense_pref3c_params.csv'
for fn in (fn_full, fn_alt):
    try:
        df = pd.read_csv(fn)
        print(f"Loaded {fn} — {df.shape[0]} rows, {df.shape[1]} cols\n")
        print(df.to_string(index=False))
        break
    except FileNotFoundError:
        continue
else:
    print('No inspection CSV found in dense_pref3c_inspection/')

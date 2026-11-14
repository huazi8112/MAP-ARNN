import json,pickle
import numpy as np
import torch
import run_strict as run

torch.set_num_threads(1)
o=run.original
np.random.seed(42);torch.manual_seed(42)
clean=o.generate_lorenz_data_aligned(o.T_TOTAL_GEN)[o.DISCARD_STEPS:]
np.random.seed(42);torch.manual_seed(42)  # Original get_benchmark_data reseeds after generating clean data.
data=o.add_snr_noise(clean,20)
expected,_=o.evaluate_map_and_pure(data,return_full_history=True)
np.random.seed(42);torch.manual_seed(42)
actual,_=run.ns['evaluate_map_and_pure'](data,return_full_history=True)
error=float(np.max(np.abs(np.asarray(actual)-expected)))
assert error==0
fpr,delay=o.evaluate_detection(expected,'MAP-ARNN',is_prob=True)
with open(run.ROOT/'original_frozen.pkl','rb') as f: frozen=pickle.load(f)
saved=frozen['plot_data']['MAP-ARNN (Ours)']['delay'][0]
result=dict(instrumentation_max_error=error,seed42_snr20_MAP_delay=delay,
    frozen_MAP_delay=float(saved),frozen_matches=bool(np.isclose(delay,saved)),original_fpr=fpr)
(run.ROOT/'original_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(result)

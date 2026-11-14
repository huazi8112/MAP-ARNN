from pathlib import Path
import argparse,inspect,json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import paired_diagnostic as diagnostic
run=diagnostic.run
ROOT=Path(__file__).resolve().parent/'paired_formal'
ROOT.mkdir(exist_ok=True)

def main(shard,seed_start=6001,shards=3,seed_count=10,architecture_snr=20,only_arch=False,reuse_indicator=False):
    run.torch.set_num_threads(1)
    source=inspect.getsource(run.core.evaluate_map_and_pure)
    assert source.count('X_data[t + 1:t + L_pred]')==1
    source=source.replace('X_data[t + 1:t + L_pred]','X_data[t:t + L_pred - 1]')
    source=source.replace('if fuser.calibrated:\n                base_noise = np.mean(Noise_Floor_h[:len(calib_Bias)]) if len(calib_Bias) > 0 else 0.1',
        'if t > T_CALIB_START:\n                base_noise = np.mean(Noise_Floor_h[:T_CALIBRATION_END - T_CALIB_START])')
    assert 'if t > T_CALIB_START:\n                base_noise' in source
    exec(compile(source,'aligned_monitor_target_consistent_bias','exec'),run.core.__dict__)
    run.core.T_DRIFT_START=3000;run.core.T_DRIFT_END=3700
    null,drift=diagnostic.signals()
    path=ROOT/f'raw_shard{shard}.csv';records=pd.read_csv(path).to_dict('records') if path.exists() else []
    for seed in list(range(seed_start,seed_start+seed_count))[shard::shards]:
        groups=[('Architecture',architecture_snr,run.ARCH)] if only_arch else [('Indicator',5,run.COMP),('Architecture',architecture_snr,run.ARCH)]
        for group,snr,modes in groups:
            if sum(r['seed']==seed and r['group']==group for r in records)==len(modes):continue
            sigma=np.sqrt(np.mean(null[:3000]**2)/10**(snr/10))
            noise=np.random.default_rng(seed*100+snr).normal(size=null.shape)*sigma
            risks={}
            for no_map in ([False,True] if group=='Architecture' else [False]):
                for name,clean in [('null',null),('drift',drift)]:
                    cache=ROOT/f'indicators_{group}_{seed}_{name}_{int(no_map)}.npz'
                    if reuse_indicator and snr==5 and not no_map and not cache.exists():
                        import shutil
                        batch='paired_formal' if seed<=6010 else 'paired_additional'
                        old=Path(__file__).resolve().parent/batch/f'indicators_Indicator_{seed}_{name}_0.npz'
                        assert old.exists(),old
                        shutil.copy2(old,cache)
                    if cache.exists():
                        saved=np.load(cache);cal,ind,error=saved['calibration'],saved['indicators'],float(saved['replay_error'])
                    else:
                        cal,ind,error=run.collect(clean+noise,seed,no_map)
                        np.savez_compressed(cache,calibration=cal,indicators=ind,replay_error=error)
                    assert error<1e-12
                    for mode in (['No MAP'] if no_map else [m for m in modes if m!='No MAP']):
                        risk=run.replay(cal,ind,mode)
                        np.save(ROOT/f'risk_{group}_{seed}_{name}_{mode.replace("/","_").replace(" ","_")}.npy',risk)
                        risks[name,mode]=risk
                    print(f'shard={shard} seed={seed} {group} {name} OLS={no_map} completed',flush=True)
            for mode in modes:
                a,b=risks['null',mode],risks['drift',mode]
                t=np.arange(len(a))+1351;target=(t>=3000)&(t<=3700);pre=t<2992;null_eval=(t>=3000)&(t<4490)
                assert np.allclose(a[pre],b[pre],atol=1e-12)
                neg,pos=a[target],b[target];alarm=t[target][pos>.85]
                null_alarms=t[null_eval][a[null_eval]>.85]
                prealarm=t[pre][b[pre]>.85]
                records.append(dict(group=group,snr_db=snr,seed=seed,mode=mode,
                    auc=roc_auc_score(np.r_[np.zeros(len(neg)),np.ones(len(pos))],np.r_[neg,pos]),
                    detected=int(len(alarm)>0),delay_s=(alarm[0]-3000)*.01 if len(alarm) else np.nan,
                    restricted_time_s=(alarm[0]-3000)*.01 if len(alarm) else 7.,
                    null_fpr=float((a[null_eval]>.85).mean()),null_any_alarm=int(len(null_alarms)>0),
                    null_first_alarm_index=int(null_alarms[0]) if len(null_alarms) else np.nan,
                    pre_drift_fpr=float((b[pre]>.85).mean()),pre_drift_any_alarm=int(len(prealarm)>0),
                    shared_sigma=sigma))
            pd.DataFrame(records).to_csv(path,index=False)
            print(f'Rows saved: {len(records)}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--seed-start',type=int,default=6001);p.add_argument('--shards',type=int,default=3);p.add_argument('--output',default='paired_formal');p.add_argument('--seed-count',type=int,default=10);p.add_argument('--architecture-snr',type=int,default=20);p.add_argument('--only-arch',action='store_true');p.add_argument('--reuse-indicator',action='store_true');a=p.parse_args()
    ROOT=Path(__file__).resolve().parent/a.output;ROOT.mkdir(exist_ok=True)
    main(a.shard,a.seed_start,a.shards,a.seed_count,a.architecture_snr,a.only_arch,a.reuse_indicator)

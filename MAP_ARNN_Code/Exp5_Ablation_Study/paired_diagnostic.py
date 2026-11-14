"""Frozen diagnostic: paired drift/null, long stationary prefix; no model changes."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from sklearn.metrics import roc_auc_score
import run_ablation as run

OUT=Path(__file__).resolve().parent/'paired_diagnostic'
OUT.mkdir(exist_ok=True)

def signals():
    c=run.core;dt=.01;n=6500;fork=5000
    initial=[np.sqrt((8/3)*19),np.sqrt((8/3)*19),19.]
    pre=solve_ivp(lambda t,y:c.lorenz_system_drift(t,y,lambda _:20.),(0,50),initial,t_eval=np.arange(fork+1)*dt)
    result=[]
    for drift in [False,True]:
        def schedule(t):return 20.+8.*np.clip((t-50)/7,0,1) if drift else 20.
        tail=solve_ivp(lambda t,y:c.lorenz_system_drift(t,y,schedule),(50,65),pre.y[:,-1],t_eval=np.arange(fork,n)*dt)
        state=np.concatenate([pre.y.T[:fork],tail.y.T])
        assert len(state)==n
        lifting=np.random.RandomState(42).randn(3,87)
        result.append(np.column_stack([state,np.tanh(state@lifting)])[2000:])
    assert np.array_equal(result[0][:3000],result[1][:3000])
    return result

def trace(cal,ind):
    f=run.OriginalFuser(90);f.calibrate(None,run.torch.tensor(cal));rows=[];symmetric=0.
    with run.torch.no_grad():
        for i,row in enumerate(ind):
            scores,_=f.calculate_normalized_scores(run.torch.tensor(row[None,:]))
            risk,gates,contrib=f(None,run.torch.tensor(row[None,:]))
            instant=run.torch.sigmoid(contrib.sum()-f.threshold_risk).item()
            symmetric=.05*instant+.95*symmetric
            record=dict(index=i+1351,instant_risk=instant,risk=risk.item(),symmetric_diagnostic=symmetric,threshold=f.threshold_risk.item())
            for j,name in enumerate(['LPE','Dist','Stray','AC','Bias']):
                record.update({name+'_raw':row[j],name+'_score':scores[0,j].item(),name+'_gate':gates[0,j].item(),name+'_contribution':contrib[j].item()})
            rows.append(record)
    return pd.DataFrame(rows)

def main(snr):
    run.torch.set_num_threads(1);run.core.T_DRIFT_START=3000;run.core.T_DRIFT_END=3700
    null,drift=signals();noise=np.random.default_rng(5005*100+snr).normal(size=null.shape)
    sigma=np.sqrt(np.mean(null[:3000]**2)/10**(snr/10))
    datasets={'null':null+sigma*noise,'drift':drift+sigma*noise}
    assert np.array_equal(datasets['null'][:3000],datasets['drift'][:3000])
    traces={};calibrations={};records=[]
    for name,data in datasets.items():
        file=OUT/f'cache_{snr}_{name}.npz'
        if file.exists():
            cache=np.load(file);cal=cache['calibration'];ind=cache['indicators']
        else:
            cal,ind,error=run.collect(data,5005,False)
            np.savez_compressed(file,calibration=cal,indicators=ind,replay_error=error)
        t=trace(cal,ind);t.to_csv(OUT/f'trace_{snr}_{name}.csv',index=False)
        traces[name]=t;calibrations[name]=cal
        for a,b in [(1351,1500),(1500,2201),(2201,3000),(3000,3701),(3701,4490)]:
            v=t[(t['index']>=a)&(t['index']<b)];alarms=v[v.risk>.85]
            records.append(dict(snr=snr,sequence=name,start_index=a,end_index_exclusive=b,risk_mean=v.risk.mean(),risk_min=v.risk.min(),risk_max=v.risk.max(),fpr_or_exceedance=(v.risk>.85).mean(),first_alarm_index=alarms['index'].min() if len(alarms) else None))
        print(f'{snr}dB {name} complete',flush=True)
    assert np.array_equal(calibrations['null'],calibrations['drift'])
    a=traces['null'];b=traces['drift'];before=a['index']<=2991
    assert np.allclose(a.loc[before,'risk'],b.loc[before,'risk'],atol=1e-12)
    target=(a['index']>=3000)&(a['index']<=3700)
    neg=a.loc[target,'risk'].to_numpy();pos=b.loc[target,'risk'].to_numpy()
    auc=roc_auc_score(np.r_[np.zeros(len(neg)),np.ones(len(pos))],np.r_[neg,pos])
    result=dict(seed=5005,snr_db=snr,paired_auc=auc,shared_sigma=sigma,shared_prefix_verified=True,calibration_identical=True,
                pre_drift_future_target_influence_indices=list(range(2992,3000)),
                null_post_fpr=float((neg>.85).mean()),drift_post_detection=bool((pos>.85).any()))
    pd.DataFrame(records).to_csv(OUT/f'windows_{snr}.csv',index=False)
    (OUT/f'result_{snr}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--snr',type=int,required=True);p.add_argument('--align-target',action='store_true');p.add_argument('--consistent-bias',action='store_true');args=p.parse_args()
    if args.align_target:
        import inspect
        source=inspect.getsource(run.core.evaluate_map_and_pure)
        old='X_data[t + 1:t + L_pred]'
        assert source.count(old)==1
        source=source.replace(old,'X_data[t:t + L_pred - 1]')
        if args.consistent_bias:
            source=source.replace('if fuser.calibrated:\n                base_noise = np.mean(Noise_Floor_h[:len(calib_Bias)]) if len(calib_Bias) > 0 else 0.1',
                'if t > T_CALIB_START:\n                base_noise = np.mean(Noise_Floor_h[:T_CALIBRATION_END - T_CALIB_START])')
            assert 'if t > T_CALIB_START:\n                base_noise' in source
        exec(compile(source,'aligned_monitor_target','exec'),run.core.__dict__)
        OUT=OUT/('aligned_consistent_bias' if args.consistent_bias else 'aligned_target');OUT.mkdir(exist_ok=True)
    main(args.snr)

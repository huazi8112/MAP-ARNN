from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
import torch
import original_compute as original

ROOT=Path(__file__).resolve().parent
# Instrumentation only: retain original return values and capture loop-aligned histories.
source=(ROOT/'original_compute.py').read_text(encoding='utf-8-sig')
source=source.replace('    if return_full_history:\n',
    '    global captured\n    captured = dict(risk=np.asarray(Risk_h), lpe=np.asarray(LPE_smooth_h), map_alert=alert_time_map, pure_alert=alert_time_pure, pure_threshold=threshold_pure)\n    if return_full_history:\n')
ns={'__name__':'instrumented_original'}
exec(compile(source,'instrumented_original','exec'),ns)
generate=ns['generate_lorenz_data_aligned']
def generator(*args,**kwargs):
    state=np.random.get_state()
    result=generate(*args,**kwargs)
    np.random.set_state(state)
    return result
ns['generate_lorenz_data_aligned']=generator

def row(seed,condition,method,scores,threshold,legacy,legacy_fpr,first=None,offset=0):
    scores=np.asarray(scores);times=np.arange(len(scores))+offset
    post=(times>=1500)&(times<=2200)
    alarms=times[post][scores[post]>threshold]
    delay=(alarms[0]-1500)*.01 if len(alarms) else np.nan
    return dict(seed=seed,condition=condition,method=method,legacy_value=legacy,
        pre_drift_fpr=legacy_fpr,threshold=threshold,detected=int(len(alarms)>0),delay_s=delay,
        truncated_time_s=delay if len(alarms) else 7.,first_alarm_index=first,
        early_alarm=int(first is not None and first<1500))

def run(shard, shards=10, seed_start=4001, seed_stop=4101, output_prefix='raw_shard'):
    torch.set_num_threads(1)
    all_seeds=list(range(seed_start,seed_stop))
    seeds=all_seeds[shard::shards]
    cfg=dict(seeds=all_seeds,shards=shards,
        original_sha256=hashlib.sha256((ROOT/'original_compute.py').read_bytes()).hexdigest(),
        changes=['Preserve numpy state around fixed lifting map only','External repetition seeds','Capture raw loop histories; retain original scoring, padding, thresholds'],
        analysis='SNR uses original padded score axis. Sensitivity uses captured loop index. 7-second restricted first post-drift crossing; variance retains 10-step persistence.',
        cautions=['RC internal seed42 retained','Legacy sensitivity absolute timing error includes pre-drift alarms and 15s sentinel','Legacy SNR FPR includes disabled prefix','Offline score times; not strict online latency'])
    if shard == 0:
        (ROOT/'protocol.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    rows=[]
    checkpoint=ROOT/f'{output_prefix}{shard}.csv'
    if checkpoint.exists(): rows=pd.read_csv(checkpoint).to_dict('records')
    for experiment,conditions in [('SNR',[20,15,10,5,0]),('Sensitivity',[1,2,4,6,8,10])]:
      for condition in conditions:
       for seed in seeds:
        if any(r['experiment']==experiment and r['condition']==condition and r['seed']==seed for r in rows): continue
        np.random.seed(seed*100+condition);torch.manual_seed(seed)
        if experiment=='SNR':
            clean=generator(ns['T_TOTAL_GEN'])[ns['DISCARD_STEPS']:]
            data=ns['add_snr_noise'](clean,condition)
            risk,_=ns['evaluate_map_and_pure'](data,return_full_history=True)
            algorithms={'MAP-ARNN':np.asarray(risk),'RC-TPD':ns['RCTPD_Optimized'](90).detect(data)}
            for name,cls in [('KER','KER_Baseline'),('DATA-C','DATA_C_Baseline'),('DATA-R','DATA_R_Baseline')]:
                model=ns[cls]();model.fit(data[:800]);algorithms[name]=model.detect(data)
            algorithms['DRE']=ns['DRE_Baseline']().detect(data)
            algorithms['FNN']=ns['train_fnn_and_detect'](data)
            for name,scores in algorithms.items():
                fpr,legacy=ns['evaluate_detection'](scores,name,is_prob=name=='MAP-ARNN')
                safe=np.asarray(scores)[200:1400];mean=safe.mean();std=safe.std()
                threshold=.85 if name=='MAP-ARNN' else mean+(3*max(std,mean*.1+1e-5) if name=='RC-TPD' else 4*std)
                alarms=np.flatnonzero(np.asarray(scores)>threshold)
                rows.append(dict(experiment=experiment,**row(seed,condition,name,scores,threshold,legacy,fpr,int(alarms[0]) if len(alarms) else None)))
        else:
            clean=generator(ns['T_TOTAL_GEN'],target_rho=20.+condition)
            data=(clean+np.random.normal(0,.15,clean.shape))[ns['DISCARD_STEPS']:]
            a,b=ns['evaluate_map_and_pure'](data);cap=ns['captured']
            for name,key,threshold,legacy,first in [('MAP-ARNN','risk',.85,a,cap['map_alert']),('ARNN','lpe',cap['pure_threshold'],b,cap['pure_alert'])]:
                values=cap[key];times=np.arange(len(values))+30
                fpr=np.mean(values[(times>1350)&(times<1500)]>threshold)
                rows.append(dict(experiment=experiment,**row(seed,condition,name,values,threshold,legacy,fpr,first,offset=30)))
            variance=pd.Series(data[:,0]).rolling(300).var().fillna(0).to_numpy()
            tr=variance[300:800];threshold=max(tr.mean()+4*tr.std(),tr.max()*1.2)
            persistent=np.array([np.all(variance[t:t+10]>threshold) for t in range(len(variance))])
            legacy=ns['run_baseline_variance'](data)
            fpr=np.mean(persistent[1351:1500]);alarms=np.flatnonzero(persistent)
            rows.append(dict(experiment=experiment,**row(seed,condition,'Variance',persistent.astype(float),.5,legacy,fpr,int(alarms[0]) if len(alarms) else None)))
        pd.DataFrame(rows).to_csv(checkpoint,index=False)
        print(f'{shard} {experiment} {condition} {seed} completed',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=10)
    p.add_argument('--seed-start',type=int,default=4001)
    p.add_argument('--seed-stop',type=int,default=4101)
    p.add_argument('--output-prefix',default='raw_shard')
    args=p.parse_args()
    run(args.shard,args.shards,args.seed_start,args.seed_stop,args.output_prefix)

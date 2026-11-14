"""Paired ablations of the original benchmark. No hypothesis tests."""
from pathlib import Path
import sys, argparse, json, time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'Exp3_Robustness_Benchmark'))
import original_compute as core
OriginalFuser=core.StandardizedGatedFuser
SEEDS=list(range(5001,5011))
COMP=['Full System','w/o LPE','w/o Dist','w/o Stray','w/o AC','w/o Bias','LPE Only']
ARCH=['Full System','No Gating','No Sigmoid','No MAP']

class Recorder(OriginalFuser):
    latest=None
    def __init__(self,*a,**k):
        super().__init__(*a,**k);Recorder.latest=self;self.history=[];self.reference=[]
    def calibrate(self,features,indicators):
        self.calibration=indicators.detach().numpy().copy()
        return super().calibrate(features,indicators)
    def forward(self,features,indicators):
        self.history.append(indicators.detach().numpy().copy()[0])
        result=super().forward(features,indicators)
        self.reference.append(result[0].item())
        return result

def ols(model,features,targets):
    target=targets.reshape(features.shape[0],-1)
    coef=torch.linalg.pinv(features)@target
    model.A_dl.copy_(coef.T)
    return torch.sqrt(torch.nn.functional.mse_loss(features@coef,target))

def replay(cal,ind,mode):
    f=OriginalFuser(core.D_total);f.calibrate(None,torch.tensor(cal))
    mask={'w/o LPE':[0],'w/o Dist':[1],'w/o Stray':[2],'w/o AC':[3],'w/o Bias':[4],'LPE Only':[1,2,3,4]}.get(mode,[])
    result=[]
    with torch.no_grad():
        for row in ind:
            scores,_=f.calculate_normalized_scores(torch.tensor(row[None,:]))
            # Controls use unmasked scores; ablation removes direct summands only.
            f.spatial_gate_ema=.1*torch.sigmoid((scores[:,1]-3.5)*2)+.9*f.spatial_gate_ema
            f.struct_gate_ema=.1*torch.sigmoid((scores[:,4]-3.5)*2)+.9*f.struct_gate_ema
            gates=torch.ones_like(scores)
            if mode not in ['No Gating','LPE Only']:
                gates[0,0]=f.struct_gate_ema;gates[0,2]=f.spatial_gate_ema
            scores[:,mask]=0
            score=torch.sum(scores*gates)-f.threshold_risk
            instant=torch.clamp(score/4,0,1) if mode=='No Sigmoid' else torch.sigmoid(score)
            alpha=.05 if instant>f.risk_ema else .001
            f.risk_ema=alpha*instant+(1-alpha)*f.risk_ema
            result.append(f.risk_ema.item())
    return np.asarray(result)

def collect(data,seed,no_map):
    torch.manual_seed(seed);core.StandardizedGatedFuser=Recorder
    solver=core.train_ARNN_LSE_differentiable
    if no_map:core.train_ARNN_LSE_differentiable=ols
    try:
        core.evaluate_map_and_pure(data,return_full_history=True)
        f=Recorder.latest;cal=f.calibration;ind=np.asarray(f.history)
        check=replay(cal,ind,'Full System')
        error=float(np.max(np.abs(check-np.asarray(f.reference))))
        assert error<1e-12,error
        return cal,ind,error
    finally:
        core.StandardizedGatedFuser=OriginalFuser;core.train_ARNN_LSE_differentiable=solver

def metrics(risk):
    times=np.arange(len(risk))+core.T_CALIBRATION_END+1
    before=times<1500;after=(times>=1500)&(times<=2200);evaluation=times<=2200
    alarms=times[after][risk[after]>.85]
    delay=(alarms[0]-1500)*.01 if len(alarms) else np.nan
    return dict(auc=roc_auc_score((times[evaluation]>=1500).astype(int),risk[evaluation]),
                detected=int(len(alarms)>0),delay_s=delay,restricted_time_s=delay if len(alarms) else 7.,
                pre_drift_fpr=float(np.mean(risk[before]>.85)))

def main(shard):
    torch.set_num_threads(1);ROOT.mkdir(exist_ok=True)
    signal=core.generate_lorenz_data_aligned(core.T_TOTAL_GEN)[core.DISCARD_STEPS:]
    records=[];output=ROOT/f'raw_shard{shard}.csv'
    if output.exists():records=pd.read_csv(output).to_dict('records')
    for seed in SEEDS[shard::3]:
        for group,snr,modes in [('Indicator',5,COMP),('Architecture',20,ARCH)]:
            if sum(r['seed']==seed and r['group']==group for r in records)==len(modes):continue
            np.random.seed(seed*100+snr);data=core.add_snr_noise(signal,snr)
            for no_map in ([False,True] if group=='Architecture' else [False]):
                cache=ROOT/f'indicators_{group}_{seed}_{"ols" if no_map else "ridge"}.npz'
                tick=time.time()
                if cache.exists():
                    saved=np.load(cache);cal=saved['calibration'];ind=saved['indicators'];error=float(saved['replay_error'])
                else:
                    cal,ind,error=collect(data,seed,no_map)
                    np.savez_compressed(cache,calibration=cal,indicators=ind,replay_error=error)
                for mode in (['No MAP'] if no_map else [m for m in modes if m!='No MAP']):
                    if any(r['seed']==seed and r['group']==group and r['mode']==mode for r in records):continue
                    risk=replay(cal,ind,mode);assert np.isfinite(risk).all()
                    records.append(dict(group=group,snr_db=snr,seed=seed,mode=mode,replay_error=error,**metrics(risk)))
                    np.save(ROOT/f'risk_{group}_{seed}_{mode.replace("/","_").replace(" ","_")}.npy',risk)
                pd.DataFrame(records).to_csv(output,index=False)
                print(f'shard={shard} seed={seed} group={group} no_map={no_map} seconds={time.time()-tick:.1f}',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True)
    main(parser.parse_args().shard)

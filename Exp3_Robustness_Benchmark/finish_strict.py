from pathlib import Path
import sys,time,pickle,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'repeated_robustness'))
import analyze_hypotheses as stats
ROOT=Path(__file__).resolve().parent
rng=np.random.default_rng(20261104)

def paired(diff,rng,permutations=100000):
    diff=np.asarray(diff);obs=diff.mean()
    if np.all(diff==0): return float(obs),1.
    exceed=0
    for _ in range(100):
        values=(rng.choice([-1.,1.],size=(1000,len(diff)))*diff).mean(axis=1)
        exceed+=np.count_nonzero(np.abs(values)>=abs(obs)-1e-12)
    return float(obs),(exceed+1)/(100001)
def boot(values,rng,resamples=20000):
    values=np.asarray(values)
    if not len(values): return np.nan,np.nan
    means=values[rng.integers(len(values),size=(resamples,len(values)))].mean(axis=1)
    return tuple(np.quantile(means,[.025,.975]))
def friedman(matrix,rng,permutations=50000):
    q,ranksmean=stats.friedman_stat(matrix)
    ranks=np.apply_along_axis(stats.rankdata,1,matrix);n,k=ranks.shape;exceed=0
    for _ in range(50):
        ordering=np.argsort(rng.random((1000,n,k)),axis=2)
        shuffled=np.take_along_axis(np.broadcast_to(ranks,(1000,n,k)),ordering,axis=2).mean(axis=1)
        values=12*n/(k*(k+1))*((shuffled-(k+1)/2)**2).sum(axis=1)
        exceed+=np.count_nonzero(values>=q-1e-12)
    return q,ranksmean,(exceed+1)/50001
stats.paired_permutation=paired;stats.bootstrap_mean_ci=boot;stats.friedman_permutation=friedman

def main():
 while True:
    frames=[pd.read_csv(p) for p in ROOT.glob('raw_shard*.csv')]
    n=sum(len(f) for f in frames)
    print(f'Progress: {n}/5300 records',flush=True)
    if n==5300: break
    time.sleep(45)
 raw=pd.concat(frames,ignore_index=True)
 assert not raw.duplicated(['experiment','condition','seed','method']).any()
 assert raw.groupby(['experiment','condition','method']).size().eq(100).all()
 raw.to_csv(ROOT/'all_raw.csv',index=False)
 tables=[]
 for (exp,condition,method),g in raw.groupby(['experiment','condition','method'],sort=False):
    rec=dict(experiment=exp,condition=condition,method=method,n=len(g),detections=int(g.detected.sum()),early_alarms=int(g.early_alarm.sum()))
    for metric in ['legacy_value','delay_s','truncated_time_s','pre_drift_fpr']:
        v=g[metric].dropna().to_numpy();low,high=boot(v,rng)
        rec.update({metric+'_mean':np.mean(v) if len(v) else np.nan,metric+'_sd':np.std(v,ddof=1) if len(v)>1 else np.nan,metric+'_ci_low':low,metric+'_ci_high':high})
    tables.append(rec)
 table=pd.DataFrame(tables);table.to_csv(ROOT/'summary_SD_CI.csv',index=False)
 out=ROOT/'statistics';out.mkdir(exist_ok=True)
 for exp in ['SNR','Sensitivity']:
    stats.analyze(raw[raw.experiment==exp],exp,str(out),20261104)
    # Explicitly labelled tests of the historical score including sentinel/absolute error.
    historical=raw[raw.experiment==exp].copy();historical['truncated_time_s']=historical.legacy_value
    stats.analyze(historical,exp+'_legacy_metric',str(out),20261105)
 print('Statistical tests complete',flush=True)
 with open(ROOT/'original_frozen.pkl','rb') as f: old=pickle.load(f)
 plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],'pdf.fonttype':42,'font.size':10})
 fig=plt.figure(figsize=(13,8));gs=fig.add_gridspec(3,3,height_ratios=[1,1,1.35],hspace=.5,wspace=.35)
 a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,:])
 for ax in [a,b]:
    ax.plot(old['time_axis'],old['map_risk'],color='red',label='MAP-ARNN (representative run)')
    ax.plot(old['time_axis'],old['rc_norm'],color='#499bd3',ls='--',label='RC-TPD')
    ax.axvline(15,color='black',ls=':');ax.axvspan(15,30,color='#fff7ed',zorder=-1)
    ax.set_ylim(-.05,1.35);ax.set_ylabel('Score / risk');ax.grid(alpha=.15)
 a.set_xlim(0,30);a.set_title('A. Tracking profile',loc='left');a.legend(fontsize=8,ncol=2)
 b.set_xlim(13,20);b.set_title('B. Local view',loc='left');b.set_xlabel('Time (s)')
 c,d,e=[fig.add_subplot(gs[2,i]) for i in range(3)]
 colors={'MAP-ARNN':'red','ARNN':'#499bd3','Variance':'gray','RC-TPD':'#499bd3','KER':'#ff7f0e','DRE':'#2ca02c','DATA-C':'#9467bd','DATA-R':'#8c564b','FNN':'#e377c2'}
 for exp,ax,metric in [('Sensitivity',c,'legacy_value'),('SNR',d,'delay_s'),('SNR',e,'pre_drift_fpr')]:
    groups=list(table[table.experiment==exp].groupby('method',sort=False))
    if ax is e: groups.sort(key=lambda item: item[0]=='MAP-ARNN')
    markers={'MAP-ARNN':'*','ARNN':'^','Variance':'o','RC-TPD':'o','KER':'^','DRE':'s','DATA-C':'D','DATA-R':'v','FNN':'p'}
    for method,g in groups:
        g=g.sort_values('condition',ascending=exp!='SNR');x=g.condition.to_numpy();y=g[metric+'_mean'].to_numpy()
        lo=g[metric+'_ci_low'].to_numpy();hi=g[metric+'_ci_high'].to_numpy()
        ax.errorbar(x,y,yerr=np.maximum(0,np.array([y-lo,hi-y])),color=colors[method],marker=markers[method],capsize=3,lw=1.6 if method=='MAP-ARNN' else 1.3,label=method,ms=7 if method=='MAP-ARNN' else 4,zorder=10 if method=='MAP-ARNN' else 3,clip_on=False)
    ax.grid(alpha=.2)
    if exp=='SNR': ax.set_xlim(21,-1);ax.set_xticks([20,15,10,5,0]);ax.set_xlabel('SNR (dB)')
 c.set(title='C. Sensitivity (original metric)',xlabel='Parameter change magnitude',ylabel='Absolute timing error / penalty (s)');c.legend(fontsize=7)
 d.set(title='D. Robustness',ylabel='Delay among detected runs (s)')
 e.set(title='E. Reliability',ylabel='Original pre-drift FPR');e.set_yscale('symlog',linthresh=.001)
 e.set_ylim(0,table.loc[table.experiment=='SNR','pre_drift_fpr_ci_high'].max()*1.4)
 handles,labels=d.get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=7,fontsize=8)
 fig.subplots_adjust(bottom=.12,top=.96)
 fig.savefig(ROOT/'Figure_original_style_CI.png',dpi=200);fig.savefig(ROOT/'Figure_original_style_CI.pdf')
 maprows=table[table.method=='MAP-ARNN']
 (ROOT/'RESULTS.md').write_text('# Strict original benchmark results\n\nCompleted paired repetitions over 100 random seeds. The original model, threshold rules, padding and evaluation definitions were retained. See protocol.json for the code hash and seed range.\n\n'+
 '图A/B为原保存的单次代表性运行；C为原定义的绝对时差/惩罚指标，不误称真实延迟；D为成功检出的条件平均延迟；E为原定义误报率。误差棒为运行级bootstrap 95%区间。检出次数见汇总表。\n\n'+
 '敏感性补充FPR在校准后13.51–15秒计算，不属于旧图已报告指标；SNR FPR保持原区间，包含停用检测前缀。两者不可直接跨实验比较。\n\n'+
 '主要检验：7秒内首次漂移后报警的截断时间（SNR保留旧填充时间轴，敏感性使用循环索引）；同时检验配对检出率及FPR。历史指标检验另以legacy_metric文件标识，敏感性原指标包含提前报警的绝对时差及15秒漏检惩罚，不能解释为纯检测速度。\n\n'+
 '置换Friedman、双侧配对标签置换和精确McNemar；Holm分别校正每实验每指标族的30或12项比较。配对置换依赖零假设下标签可交换；不声称仅检验均值相等而不需其他条件。置信区间为逐项区间，不是同时置信区间。全零误报的退化区间不是总体零误报证明。\n\n'+
 '原代码中的离线目标使用、填充偏移与原校准规则不在本轮修改；输出不能解释为严格在线端到端性能。\n\n'+maprows.to_string(index=False),encoding='utf-8')
 print('All outputs saved',flush=True)

if __name__=='__main__':main()

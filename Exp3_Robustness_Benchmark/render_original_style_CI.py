from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
table=pd.read_csv(ROOT/'summary_SD_CI.csv')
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

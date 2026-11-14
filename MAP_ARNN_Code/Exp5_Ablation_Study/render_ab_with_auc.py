from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description='Render Figure 6 from archived or regenerated results.')
parser.add_argument('--results', type=Path, help='Combined Indicator and Architecture CSV from a fresh run.')
args=parser.parse_args()
OUT=ROOT/('regenerated_figure6' if args.results else 'selected_original_style')
OUT.mkdir(exist_ok=True)
data=pd.read_csv(args.results or ROOT/'paired_additional'/'combined_20seeds.csv')
comp=data[(data.group=='Indicator')&(data.seed==6012)].set_index('mode')
arch=data[data.group=='Architecture'] if args.results else pd.read_csv(ROOT/'architecture_5db_20seeds'/'all_runs.csv')
arch=arch[arch.seed==6018].set_index('mode').loc[['Full System','No Gating','No Sigmoid','No MAP']]
order=['Full System','w/o Dist','w/o LPE','w/o Stray','w/o AC','w/o Bias','LPE Only']
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],'pdf.fonttype':42,'ps.fonttype':42,
                     'font.size':11,'axes.labelsize':12,'axes.titlesize':13,'axes.linewidth':.8})
fig,(a,b)=plt.subplots(1,2,figsize=(14,5.3),gridspec_kw={'width_ratios':[1.12,1]})
fig.subplots_adjust(left=.07,right=.94,bottom=.16,top=.85,wspace=.36)
red='#D62728';gray='#8A8A8A';blue='#1F77B4';auc_color='#50348A'
offsets={'Full System':(-26,25),'w/o LPE':(58,12),'w/o Stray':(58,-17),'w/o AC':(-20,12),
         'w/o Bias':(-20,-24),'w/o Dist':(-54,-20),'LPE Only':(-54,16)}
for mode in order:
    r=comp.loc[mode];detected=bool(r.detected);x=r.delay_s if detected else 7.
    color=red if mode=='Full System' else ('#333333' if mode=='LPE Only' else '#AAAAAA')
    marker='*' if mode=='Full System' else ('s' if mode=='LPE Only' else 'o')
    a.scatter(x,r.auc,s=210 if mode=='Full System' else 65,marker=marker,facecolor=color if detected else 'white',
              edgecolor=color,linewidth=1.3,zorder=20 if mode=='Full System' else 5)
    a.annotate(mode+(' (ND)' if not detected else ''),(x,r.auc),xytext=offsets[mode],textcoords='offset points',
               fontsize=10.5,fontweight='bold' if mode=='Full System' else 'normal',ha='center',
               arrowprops=dict(arrowstyle='-',color=color,lw=.7))
a.axvline(7,color='#BBBBBB',ls=':',lw=.9)
a.set(xlim=(4.5,7.6),ylim=(.735,.985),xlabel='Detection Delay (s) ← Better',ylabel='AUC Score (Higher is Better)')
a.set_title('A. Indicator Ablation: Agility vs. Accuracy',loc='left',fontweight='bold',pad=17)
a.text(.98,.025,'Open markers at 7 s: not detected (ND)',transform=a.transAxes,ha='right',fontsize=9,color='#555555')
a.grid(ls=':',alpha=.4);a.set_axisbelow(True)
x=list(range(4));labels=['Full Arch','No Gating','No Sigmoid','No MAP']
bars=b.bar(x,arch.delay_s.to_numpy(),color=[red,blue,gray,gray],width=.52,alpha=.9,zorder=2)
b.set_xticks(x,labels);b.set(ylim=(0,5.65),ylabel='Detection Delay (s)')
b.set_title('B. Architecture Ablation: Delay and AUC',loc='left',fontweight='bold',pad=17)
b.grid(axis='y',ls=':',alpha=.4);b.set_axisbelow(True)
for bar in bars:
    b.text(bar.get_x()+bar.get_width()/2,bar.get_height()-.12,f'{bar.get_height():.2f}s',ha='center',va='top',
           fontsize=11,fontweight='bold',color='white')
right=b.twinx();right.set_ylim(.74,1.01);right.set_yticks([.75,.80,.85,.90,.95,1.00])
right.set_ylabel('AUC Score (Higher is Better)',color=auc_color)
right.tick_params(axis='y',colors=auc_color);right.spines['right'].set_color(auc_color)
right.plot(x,arch.auc.to_numpy(),color=auc_color,marker='D',markersize=6,lw=1.5,zorder=10)
for i,value in enumerate(arch.auc):
    right.annotate(f'{value:.3f}',(i,value),xytext=(0,10),textcoords='offset points',ha='center',
                   fontsize=10.5,color=auc_color,fontweight='bold',zorder=20,bbox=dict(fc='white',ec='none',alpha=.9,pad=.8))
b.legend(handles=[Patch(fc=gray,label='Detection delay (left axis)'),Line2D([0],[0],color=auc_color,marker='D',label='AUC (right axis)')],
         loc='upper center',frameon=False,fontsize=10)
for ax in [a,b,right]:ax.spines['top'].set_visible(False)
a.spines['right'].set_visible(False)
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'Figure6_AB_with_AUC.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
caption='Figure 6. Selected paired-run ablation results at 5 dB. (A) AUC versus detection delay for indicator ablations, seed 6012. Open markers at 7 s denote no detection within the evaluation window (ND), not measured delays. (B) Architecture ablations, seed 6018: bars show detection delays on the left axis and purple diamonds show AUC on the right axis. AUC compares risk scores from matched drift and no-drift sequences over the same 30–37 s interval. Panel A uses the highest Full System AUC case across seeds 6001–6020; panel B is a selected illustrative case. Both panels show single runs without uncertainty intervals; all repeated-run results are retained separately. Dist/Bias ablations remove direct score contributions while retaining gating-control paths; No Sigmoid uses the clipped-linear replacement and No MAP removes ridge regularization.'
(OUT/'Figure6_AB_caption.txt').write_text(caption,encoding='utf-8')
pd.concat([comp.loc[order].reset_index(),arch.reset_index()]).to_csv(OUT/'Figure6_AB_data.csv',index=False)
print('Saved Figure6_AB_with_AUC (PNG/PDF/SVG), caption and plotted data.')

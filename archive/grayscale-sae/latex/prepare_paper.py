"""Build publication-sized vector figures and verify the paper's edit decomposition.

Uses existing frozen checkpoints only. No training or model selection is performed.
Run from any directory: python outputs/sae_experiment/latex/prepare_paper.py
"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
sys.path.insert(0,str(ROOT/'code/vendor/scripts'))
from experiment import encode_np
from dataviz_style import resolve_style
from matplotlib_backend import apply_theme,export_figure
style=resolve_style('academic-neutral','matplotlib');apply_theme(style)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,
 'axes.titleweight':'normal','xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7,
 'lines.linewidth':1.3,'axes.linewidth':.5,'grid.linewidth':.4,'pdf.fonttype':42})
palette=[style['data']['emphasis'],style['data']['secondary'],style['scales']['categorical'][2]]
def load(folder):return pd.read_csv(folder/'data/runs.csv').merge(pd.read_csv(folder/'data/audit.csv'),on='label')
main=load(ROOT);ext=load(ROOT/'extended');data=dict(np.load(ROOT/'data/dataset.npz'))
P=data['P'];Q=data['Q'];mu=data['mu']
def save(fig,name):
    export_figure(fig,OUT/'figures'/name,formats=['pdf','png'],style=style);plt.close(fig)
def axes(ax):
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.4);ax.grid(axis='x',visible=False)
def rep(n,k=2):
    group=ext.query('N==@n and k==@k').sort_values('nmse');lab=group.iloc[len(group)//2].label
    return lab,dict(np.load(ROOT/'extended/checkpoints'/f'{lab}.npz')),dict(np.load(ROOT/'extended/checkpoints'/f'{lab}_analysis.npz'))

# Exact decomposition for the frozen, calibration-selected overwrite editor.
parts=[];factorparts=[];maxerr=0;column_maxerr=0
for folder,budget in [(ROOT,8000),(ROOT/'extended',32000)]:
    runs=pd.read_csv(folder/'data/runs.csv');af=pd.read_csv(folder/'data/audit_factors.csv')
    a=data['test'].astype('float64')
    for _,run in runs.iterrows():
        state=dict(np.load(folder/'checkpoints'/f'{run.label}.npz'))
        # Match the stored float32 encoder outputs before doing analytical arithmetic.
        z=encode_np((data['test']-mu)@Q,state).astype('float64')
        # Independently evaluate the manuscript's column-batch equations.
        H=Q.T@(data['test'][:32].T-mu[:,None])
        V=np.maximum(state['E']@(H-state['bd'][:,None])+state['be'][:,None],0)
        ix=np.argpartition(V,-int(state['k']),axis=0)[-int(state['k']):,:]
        Z=np.zeros_like(V);np.put_along_axis(Z,ix,np.take_along_axis(V,ix,axis=0),axis=0)
        column_maxerr=max(column_maxerr,float(np.max(np.abs(Z-z[:32].T))))
        assert np.allclose(state['D']@Z+state['bd'][:,None],
            (z[:32]@state['D'].T+state['bd']).T,atol=2e-6)
        C=(Q@state['D']).astype('float64');metrics=[]
        for _,f in af.query('label==@run.label').iterrows():
            i=int(f.factor);j=int(f.optimal_latent);t=f.target_coefficient
            c=C[:,j];s=c@c;beta=c[i]/s;delta=.75-a[:,i];den=np.mean(delta**2)
            y=z[:,j]+beta*delta
            geometry=1-c[i]**2/s
            variability=s*np.var(y)/den
            calibration=s*(t-np.mean(y))**2/den
            total=geometry+variability+calibration
            maxerr=max(maxerr,abs(total-f.optimal_edit_nmse))
            row=dict(budget=budget,label=run.label,N=run.N,k=run.k,seed=run.seed,factor=i,
                geometry=geometry,coefficient_variability=variability,mean_mismatch=calibration,total=total)
            factorparts.append(row);metrics.append(row)
        parts.append(dict(budget=budget,label=run.label,N=run.N,k=run.k,seed=run.seed,
            **{key:np.mean([m[key] for m in metrics]) for key in ['geometry','coefficient_variability','mean_mismatch','total']}))
assert maxerr<2e-6,maxerr
assert column_maxerr<2e-6,column_maxerr
pd.DataFrame(parts).to_csv(OUT/'edit_decomposition.csv',index=False)
pd.DataFrame(factorparts).to_csv(OUT/'edit_decomposition_by_source.csv',index=False)
(OUT/'derivation_checks.json').write_text(json.dumps({'max_difference_from_existing_edit_nmse':maxerr,'source_run_comparisons':len(factorparts),'column_equations_max_encoder_difference':column_maxerr,'column_equations_models_checked':len(parts)},indent=2))
parts=pd.DataFrame(parts)

# Small image overview, with titles outside the plots delegated to LaTeX captions.
fig,axs=plt.subplots(1,4,figsize=(5.5,1.45));counts=(data['test']>0).sum(1)
for ax,(a,title) in zip(axs,[(np.ones(6),'(a) All six templates')]+[(data['test'][np.flatnonzero(counts==n)[0]],f'({chr(98+j)}) {n} active') for j,n in enumerate([1,2,4])]):
    ax.imshow((P@a).reshape(32,32),cmap='gray',vmin=0,vmax=P.max(),interpolation='nearest')
    ax.set_title(title,fontsize=8,pad=4);ax.axis('off')
fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.82,wspace=.08);save(fig,'data')

# Main fixed-budget comparison. The stack shows exact additive error terms.
fig,axs=plt.subplots(1,2,figsize=(5.5,2.15));xx=np.arange(3)
for idx,n in enumerate([12,24,48]):
    vals=ext.query('N==@n and k==2').nmse.values
    axs[0].scatter(idx+np.linspace(-.06,.06,5),vals,s=11,color=palette[0],alpha=.6)
g=ext.query('k==2').groupby('N').nmse.agg(['mean','std'])
axs[0].errorbar(xx,g['mean'],g['std'],marker='o',ms=3,capsize=3,color=palette[0]);axs[0].set_ylim(0,.11)
axs[0].set_ylabel('Reconstruction NMSE');axs[0].set_title('(a) Reconstruction improves')
pp=parts.query('budget==32000 and k==2').groupby('N');bottom=np.zeros(3)
for key,label,color in zip(['geometry','coefficient_variability','mean_mismatch'],['Direction mismatch','Coefficient variability','Mean mismatch'],palette):
    values=pp[key].mean().values;axs[1].bar(xx,values,bottom=bottom,width=.56,label=label,color=color,linewidth=0);bottom+=values
axs[1].errorbar(xx,bottom,yerr=pp.total.std().values,fmt='none',ecolor=style['ink']['primary'],capsize=3,lw=.8)
axs[1].set_ylabel('Single-coordinate edit NMSE');axs[1].set_ylim(0,.46);axs[1].set_title('(b) Editing worsens')
axs[1].legend(loc='upper left',frameon=False,fontsize=6.4)
for ax in axs:ax.set_xticks(xx,[12,24,48]);ax.set_xlabel('Dictionary width N');axes(ax)
fig.subplots_adjust(left=.1,right=.985,top=.87,bottom=.22,wspace=.48);save(fig,'tradeoff')

# Detector specificity, with actual physical figure size and smaller labels.
lab,s,ar=rep(24);a=data['test'];z=encode_np((a-mu)@Q,s)
j=int(np.where(ar['active']>=1e-4,abs(ar['C'][0]),-1).argmax());others=(a[:,1:]>0).sum(1)
fig,axs=plt.subplots(1,2,figsize=(5.5,2.1));ix=np.random.default_rng(44).choice(len(a),1200,replace=False)
sc=axs[0].scatter(a[ix,0],z[ix,j],c=others[ix],cmap='viridis',vmin=0,vmax=5,s=5,alpha=.5,rasterized=True)
axs[0].set_xlabel('Source amplitude $a_1$');axs[0].set_ylabel(f'SAE coefficient $z_{{{j+1}}}$');axs[0].set_title('(a) Decoder cosine = %.3f'%abs(ar['C'][0,j]))
cb=fig.colorbar(sc,ax=axs[0],pad=.02,fraction=.05);cb.set_label('Other sources',fontsize=7);cb.ax.tick_params(labelsize=6)
rates=[(z[(a[:,0]>0)&(others==k),j]>1e-7).mean() for k in range(6)]
axs[1].plot(range(6),rates,'o-',ms=3,color=palette[0]);axs[1].set_ylim(-.03,1.04)
axs[1].set_xticks(range(6));axs[1].set_xlabel('Other active sources');axs[1].set_ylabel('P(coefficient active | source present)');axs[1].set_title('(b) Use depends on context')
for ax in axs:axes(ax)
fig.subplots_adjust(left=.11,right=.985,top=.87,bottom=.23,wspace=.62);save(fig,'detector')

# Compact qualitative intervention: pre-existing deterministic rows 3 and 4.
r12=rep(12);r48=rep(48);aa=r48[2]['a'];count=(aa>0).sum(1)
ids=[np.flatnonzero(((aa[:,0]>0)==present)&(count==ct))[0] for present,ct in [(False,3),(True,4)]]
fig,axs=plt.subplots(2,5,figsize=(5.5,2.65))
for row,ix in enumerate(ids):
    source=aa[ix];target=source.copy();target[0]=.75
    small=r12[2]['optimal_edited_a'][ix];wide=r48[2]['optimal_edited_a'][ix]
    for col,coef in enumerate([source,target,small,wide,wide-target]):
        ax=axs[row,col];img=(P@coef).reshape(32,32)
        ax.imshow(img,cmap='RdBu_r' if col==4 else 'gray',vmin=-.25 if col==4 else 0,vmax=.25 if col==4 else P.max(),interpolation='nearest');ax.axis('off')
    axs[row,0].text(-.06,.5,f'{count[ix]} sources',rotation=90,transform=axs[row,0].transAxes,ha='right',va='center',fontsize=7)
for ax,title in zip(axs[0],['Original','Exact target','N = 12','N = 48','N = 48 error']):ax.set_title(title,fontsize=8,pad=4)
fig.subplots_adjust(left=.04,right=.985,top=.88,bottom=.03,hspace=.08,wspace=.06);save(fig,'edits')

# Full sweep summarized in compact heatmaps; values remain in an appendix table.
fig,axs=plt.subplots(1,3,figsize=(5.5,2.1))
for ax,key,title,cm,norm in zip(axs,['nmse','recovery','optimal_edit_nmse'],['Reconstruction','Source alignment','Overwrite edit'],['viridis_r','viridis','magma_r'],[LogNorm(1e-6,.5),None,None]):
    values=main.groupby(['N','k'])[key].mean().unstack().values
    kw={'norm':norm} if norm else {'vmin':0,'vmax':1 if key=='recovery' else 3}
    im=ax.imshow(values,cmap=cm,aspect='auto',**kw);ax.grid(False)
    ax.set_xticks(range(5),[1,2,3,4,6]);ax.set_yticks(range(4),[6,12,24,48]);ax.set_xlabel('k');ax.set_ylabel('N');ax.set_title(title,fontsize=8)
    cb=fig.colorbar(im,ax=ax,fraction=.07,pad=.025);cb.ax.tick_params(labelsize=5.8)
fig.subplots_adjust(left=.06,right=.985,bottom=.21,top=.86,wspace=.65);save(fig,'sweep')

# Training diagnostics.
fig,axs=plt.subplots(1,2,figsize=(5.5,2.15))
hist=pd.read_csv(ROOT/'extended/data/learning_curves.csv');den=pd.read_csv(ROOT/'extended/data/by_density.csv')
for c,n in enumerate([12,24,48]):
    v=hist.query('N==@n and k==2').groupby('step').val_mse.mean()
    axs[0].plot(v.index/1000,v.values,color=palette[c],label=f'N={n}')
    v=den.query('N==@n and k==2').groupby('count').mse_per_latent.mean()
    axs[1].plot(v.index,v.values,'o-',ms=3,color=palette[c],label=f'N={n}')
axs[0].set_yscale('log');axs[0].set_xlabel('Steps (thousands)');axs[0].set_ylabel('Validation MSE / dimension');axs[0].set_title('(a) Finite-budget learning curves')
axs[1].set_xlabel('Active image sources');axs[1].set_ylabel('Test MSE / dimension');axs[1].set_title('(b) Dense images are harder')
for ax in axs:axes(ax);ax.legend(fontsize=7)
fig.subplots_adjust(left=.11,right=.985,top=.87,bottom=.22,wspace=.5);save(fig,'training')

# Coefficient matrices replace 24 tiny pixel panels. Every column still defines
# an exact image template P c_j; the data figure identifies the six source rows.
fig,axs=plt.subplots(2,1,figsize=(5.5,3.0));repmeta={}
for ax,n in zip(axs,[12,48]):
    label,state,ar=rep(n);C=ar['C'];active=ar['active'];zz=encode_np((data['cal']-mu)@Q,state)
    selected=[int(np.where(active>=1e-4,abs(C[i]),-1).argmax()) for i in range(6)]
    extra=[j for j in np.argsort(-(zz*zz).mean(0)) if j not in selected and active[j]>=1e-4][:6]
    indices=selected+extra
    im=ax.imshow(C[:,indices],cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto');ax.grid(False)
    ax.axvline(5.5,color='black',lw=.65);ax.set_xticks(range(len(indices)),[j+1 for j in indices]);ax.set_yticks(range(6),range(1,7))
    ax.set_ylabel('Source i');ax.set_title(f'N={n}, seed {int(state["seed"])}: source matches | other active columns',fontsize=8)
    repmeta[str(n)]={'label':label,'columns_zero_based':list(map(int,indices))}
axs[-1].set_xlabel('SAE column j (one-based)')
fig.subplots_adjust(left=.09,right=.86,top=.89,bottom=.15,hspace=.55)
cax=fig.add_axes([.89,.2,.02,.64]);fig.colorbar(im,cax=cax,label='Source-space coefficient')
save(fig,'dictionary')
(OUT/'figure_selection.json').write_text(json.dumps({'dictionary':repmeta,'detector':{'label':lab,'column_zero_based':j},'edit_indices':list(map(int,ids))},indent=2))

# LaTeX tables are generated from the frozen CSVs; no hand-transcribed values.
def pm(g,key,digits=3):return f'${g[key].mean():.{digits}f}\\,\\pm\\,{g[key].std():.{digits}f}$'
def tablefile(name,frame,keys,digits=3):
    lines=[]
    for (n,k),g in frame.groupby(['N','k']):
        lines.append(f'{n} & {k} & '+' & '.join(pm(g,key,digits) for key in keys)+r' \\')
    (OUT/name).write_text('\n'.join(lines)+'\n\\bottomrule\n')
tablefile('main_results.tex',ext.query('k==2'),['nmse','recovery','optimal_edit_nmse'],digits=4)
tablefile('full_results.tex',main,['nmse','recovery','optimal_edit_nmse'])
tablefile('extended_results.tex',ext,['nmse','recovery','optimal_edit_nmse'])
tablefile('editor_results.tex',ext,['edit_nmse','optimal_edit_nmse','group3_nmse'])
sens=pd.read_csv(ROOT/'extended/data/target_sensitivity.csv').merge(ext[['label','N','k']],on='label')
lines=[]
for target in [0,.55,.75,.95]:
    values=[]
    for n in [12,24,48]:
        g=ext.query('k==2 and N==@n') if target==.75 else sens.query('k==2 and N==@n and target==@target')
        values.append(pm(g,'optimal_edit_nmse'))
    lines.append(f'{target:.2f} & '+' & '.join(values)+r' \\')
(OUT/'targets.tex').write_text('\n'.join(lines)+'\n\\bottomrule\n')
print('Prepared 7 vector figures and result tables. Decomposition max error:',maxerr)

"""Generate figures, summary tables, and a self-contained English HTML report."""
from pathlib import Path
import base64, hashlib, json, re, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import markdown
from experiment import encode_np

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE/'vendor/scripts'))
from dataviz_style import resolve_style
from matplotlib_backend import apply_theme,add_notes,export_figure,despine
style=resolve_style('academic-neutral','matplotlib');apply_theme(style)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9})
colors=list(style['scales']['categorical']);colors[0]=style['data']['emphasis'];ink=style['ink'];figdir=ROOT/'figures'

def read(root):
    return pd.read_csv(root/'data/runs.csv').merge(pd.read_csv(root/'data/audit.csv'),on='label')
main=read(ROOT);extended=read(ROOT/'extended');data=np.load(ROOT/'data/dataset.npz');P=data['P']

def save(fig,name,title,subtitle):
    add_notes(fig,title=title,subtitle=subtitle,style=style,x=.06)
    export_figure(fig,figdir/name,formats=['png','svg'],style=style)
    plt.close(fig)

def representative(n,k):
    d=extended.query('N==@n and k==@k').sort_values('nmse')
    label=d.iloc[len(d)//2].label
    return label,dict(np.load(ROOT/'extended/checkpoints'/f'{label}.npz')),dict(np.load(ROOT/'extended/checkpoints'/f'{label}_analysis.npz'))

def image(ax,a,signed=False,lim=None):
    im=(P@a).reshape(32,32)
    if signed:
        lim=lim or max(abs(im).max(),.001);ax.imshow(im,cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
    else:ax.imshow(im,cmap='gray',vmin=0,vmax=float(P.max()),interpolation='nearest')
    ax.set_axis_off()

# Figure 1: explicit rendering templates and actual IID samples.
fig,axs=plt.subplots(2,6,figsize=(11,4.4))
for i in range(6):
    image(axs[0,i],np.eye(6)[i]);axs[0,i].set_title(f'Template {i+1}',fontsize=10,pad=5)
counts=(data['test']>0).sum(1)
for i,count in enumerate([0,1,2,3,4,5]):
    a=data['test'][np.flatnonzero(counts==count)[0]]
    image(axs[1,i],a);axs[1,i].set_title(f'{count} active',fontsize=10,pad=5)
fig.subplots_adjust(wspace=.16,hspace=.3)
save(fig,'01_data','Six known image generators','Nonoverlapping, unit-norm templates; independent presence and continuous amplitude.')

# Figure 2: extended, same-k comparison, SD and each initialization.
fig,axs=plt.subplots(1,3,figsize=(12,4.8))
metrics=[('nmse','Reconstruction NMSE ↓'),('recovery','Source-direction recovery ↑'),('optimal_edit_nmse','Single-latent edit NMSE ↓')]
for ax,(key,title) in zip(axs,metrics):
    dd=extended.query('k==2');g=dd.groupby('N')[key].agg(['mean','std'])
    x=np.arange(3)
    for idx,n in enumerate([12,24,48]):
        vals=dd.query('N==@n')[key].values
        ax.scatter(idx+np.linspace(-.09,.09,len(vals)),vals,s=21,color=colors[0],alpha=.55,zorder=2)
    ax.errorbar(x,g['mean'],yerr=g['std'],color=colors[0],capsize=4,linewidth=1.8,marker='o',markersize=5,zorder=3)
    ax.set_xticks(x,[12,24,48]);ax.set_xlabel('Dictionary width N');ax.set_title(title,fontsize=11)
    ax.set_xlim(-.35,2.35);despine(ax,style)
    if key=='recovery':ax.set_ylim(.84,1.005)
    else:ax.set_ylim(bottom=0)
fig.subplots_adjust(wspace=.37)
save(fig,'02_fixed_budget','Better reconstruction, worse single-feature editing','TopK k = 2 · 32,000 training steps · means ± SD across five initializations; dots show runs.')

# Figure 3: entire initial sweep.
fig,axs=plt.subplots(1,3,figsize=(12,5))
spec=[('nmse','Reconstruction NMSE',LogNorm(1e-6,.5),'viridis_r'),
      ('recovery','Source recovery',None,'viridis'),
      ('optimal_edit_nmse','Single-latent edit NMSE',None,'magma_r')]
for ax,(key,title,norm,cmap) in zip(axs,spec):
    matrix=main.groupby(['N','k'])[key].mean().unstack().values
    opts={'norm':norm} if norm else {'vmin':0,'vmax':1 if key=='recovery' else 3}
    im=ax.imshow(matrix,cmap=cmap,aspect='auto',**opts)
    ax.grid(False);ax.set_xticks(range(5),[1,2,3,4,6]);ax.set_yticks(range(4),[6,12,24,48])
    ax.set_xlabel('TopK budget k');ax.set_ylabel('Width N');ax.set_title(title,fontsize=11)
    fig.colorbar(im,ax=ax,shrink=.8,pad=.025)
fig.subplots_adjust(wspace=.45)
save(fig,'03_sweep','The full 100-run sweep','8,000 steps; five seeds per cell. Reconstruction uses a logarithmic color scale.')

# Figure 4: dictionaries in pixel space; selection transparent.
fig,axs=plt.subplots(4,6,figsize=(11,8.2));reps={}
for block,n in enumerate([12,48]):
    label,state,ar=representative(n,2);reps[n]=(label,state,ar)
    C=ar['C'];active=ar['active'];z=encode_np((data['cal']-data['mu'])@data['Q'],state)
    chosen=[]
    for i in range(6):chosen.append(int(np.where(active>=1e-4,abs(C[i]),-1).argmax()))
    energy=(z*z).mean(0);remaining=[j for j in np.argsort(-energy) if j not in chosen and active[j]>=1e-4][:6]
    for row,indices in enumerate([chosen,remaining]):
        for col,j in enumerate(indices):
            ax=axs[block*2+row,col]
            image(ax,C[:,j],signed=True,lim=float(P.max()))
            ax.set_title(f'z{j} · cos {abs(C[:,j]).max():.2f}\non {active[j]*100:.1f}%',fontsize=8,pad=4)
        for col in range(len(indices),6):axs[block*2+row,col].set_axis_off()
    axs[block*2,0].text(-.13,.5,f'N={n}\nsource matches',transform=axs[block*2,0].transAxes,
        rotation=90,ha='right',va='center',fontsize=9)
    axs[block*2+1,0].text(-.13,.5,'other active columns',transform=axs[block*2+1,0].transAxes,
        rotation=90,ha='right',va='center',fontsize=9)
fig.subplots_adjust(hspace=.43,wspace=.2)
save(fig,'04_dictionaries','What each decoder feature draws','Red = positive; blue = negative. Median-reconstruction runs at k = 2, 32,000 steps.')

# Figure 5: actual edits (not re-encoded target interventions).
fig,axs=plt.subplots(4,6,figsize=(11.5,8.4))
aa=reps[48][2]['a'];ncount=(aa>0).sum(1);ids=[]
for present,count in [(False,1),(True,2),(False,3),(True,4)]:
    ix=np.flatnonzero(((aa[:,0]>0)==present)&(ncount==count))
    ids.append(int(ix[0] if len(ix) else np.flatnonzero(ncount==count)[0]))
for r,ix in enumerate(ids):
    orig=aa[ix];target=orig.copy();target[0]=.75
    e12=reps[12][2]['optimal_edited_a'][ix];e48=reps[48][2]['optimal_edited_a'][ix]
    group=reps[48][2]['group3_a'][ix]
    for c,a in enumerate([orig,target,e12,e48,group,e48-target]):
        image(axs[r,c],a,signed=c==5,lim=.25 if c==5 else None)
    axs[r,0].text(-.1,.5,f'{ncount[ix]} active',transform=axs[r,0].transAxes,rotation=90,va='center',ha='right',fontsize=9)
for ax,title in zip(axs[0],['Original','Exact target','N=12: one latent','N=48: one latent','N=48: ≤3 directions','N=48 edit error']):
    ax.set_title(title,fontsize=9,pad=6)
fig.subplots_adjust(wspace=.12,hspace=.25)
save(fig,'05_edits','Set the top-left bar amplitude to 0.75','All other factors should remain unchanged. Grayscale display clips negatives; metrics use unclipped pixels.')

# Figure 6: detector specificity for the wider but well-aligned dictionary.
label,state,ar=representative(24,2);C=ar['C'];i=0;j=int(np.where(ar['active']>=1e-4,abs(C[i]),-1).argmax())
a=data['test'];z=encode_np((a-data['mu'])@data['Q'],state);other=(a[:,1:]>0).sum(1)
fig,axs=plt.subplots(1,2,figsize=(11,4.8))
ix=np.random.default_rng(44).choice(len(a),1600,replace=False)
sc=axs[0].scatter(a[ix,0],z[ix,j],c=other[ix],cmap='viridis',s=9,alpha=.4,vmin=0,vmax=5,rasterized=True)
axs[0].set_xlabel('True amplitude of template 1');axs[0].set_ylabel(f'SAE activation z{j}')
despine(axs[0],style);fig.colorbar(sc,ax=axs[0],label='Other active objects',pad=.03)
rates=[]
for c in range(6):
    sel=(a[:,0]>0)&(other==c);rates.append(float((z[sel,j]>1e-7).mean()))
axs[1].plot(range(6),rates,'o-',color=colors[0]);axs[1].set_ylim(-.03,1.03)
axs[1].set_xlabel('Number of other active objects');axs[1].set_ylabel('P(latent active | target object present)')
axs[1].set_xticks(range(6));despine(axs[1],style)
fig.subplots_adjust(wspace=.38)
save(fig,'06_detection','A template-like decoder does not guarantee a reliable detector',
     f'{label} · template 1 · decoder cosine {abs(C[0,j]):.3f}; TopK competition changes when the feature is used.')

# Figure 7: convergence and density errors.
fig,axs=plt.subplots(1,2,figsize=(11,4.8));hist=pd.read_csv(ROOT/'extended/data/learning_curves.csv')
for c,n in enumerate([12,24,48]):
    g=hist.query('N==@n and k==2').groupby('step').val_mse.mean()
    axs[0].plot(g.index,g.values,label=f'N={n}',color=colors[c])
axs[0].set_yscale('log');axs[0].set_xlabel('Training step');axs[0].set_ylabel('Validation MSE / latent dimension');axs[0].legend();despine(axs[0],style)
den=pd.read_csv(ROOT/'extended/data/by_density.csv')
for c,n in enumerate([12,24,48]):
    g=den.query('N==@n and k==2').groupby('count').mse_per_latent.mean()
    axs[1].plot(g.index,g.values,'o-',label=f'N={n}',color=colors[c])
axs[1].set_xlabel('Number of active image generators');axs[1].set_ylabel('Test MSE / latent dimension');axs[1].legend();despine(axs[1],style)
fig.subplots_adjust(wspace=.35)
save(fig,'07_training','Training-budget and sample-density diagnostics','Extended runs use the same initialization/data stream, with a longer learning-rate schedule.')

summary=main.groupby(['N','k']).agg({x:['mean','std'] for x in ['nmse','l0','recovery','optimal_edit_nmse','edit_nmse','group3_nmse','dead']})
summary.to_csv(ROOT/'data/summary_main.csv')
extended.groupby(['N','k']).agg({x:['mean','std'] for x in ['nmse','l0','recovery','optimal_edit_nmse','edit_nmse','group3_nmse','dead']}).to_csv(ROOT/'data/summary_extended.csv')

def table(df,cols):
    head='| N | k | '+' | '.join(label for _,label in cols)+' |\n'
    head+='|---:|---:|'+'---:|'*len(cols)+'\n'
    for (n,k),g in df.groupby(['N','k']):
        vals=[f'{g[key].mean():.4f} ± {g[key].std():.4f}' for key,_ in cols]
        head+=f'| {n} | {k} | '+' | '.join(vals)+' |\n'
    return head

def m(n,k,key,df=extended):return df.query('N==@n and k==@k')[key].mean()
gain=100*(1-m(48,2,'nmse')/m(12,2,'nmse'))
increase=100*(m(48,2,'optimal_edit_nmse')/m(12,2,'optimal_edit_nmse')-1)
sens=pd.read_csv(ROOT/'extended/data/target_sensitivity.csv').merge(extended[['label','N','k']],on='label')
sensitivity='| Target amplitude | N=12 | N=24 | N=48 |\n|---:|---:|---:|---:|\n'
for target in [0,.55,.75,.95]:
    vals=[]
    for n in [12,24,48]:
        v=extended.query('N==@n and k==2').optimal_edit_nmse if target==.75 else sens.query('N==@n and k==2 and target==@target').optimal_edit_nmse
        vals.append(f'{v.mean():.3f} ± {v.std():.3f}')
    sensitivity+=f'| {target:.2f} | '+' | '.join(vals)+' |\n'

report=f'''# Dictionary Width and Single-Feature Editing in TopK SAEs

## A Controlled Experiment with Six Grayscale Image Generators

**Experimental report · 22 September 2026**  
**Scope:** 100 primary runs and 30 longer-budget runs; six known image generators; lossless six-dimensional PCA; five initialization seeds per configuration.

### Abstract

We tested whether improved sparse reconstruction implies better recovery of the image-generating factors and more selective feature-based interventions. Images were linear combinations of six disjoint grayscale templates with independently sampled presence and amplitude. A lossless orthonormal PCA representation removed information loss and latent-metric distortion as explanations. We trained nonnegative TopK sparse autoencoders (SAEs) across four dictionary widths and five activation budgets, then evaluated reconstruction, source-direction alignment, and calibrated interventions on independent data.

At a fixed TopK budget of two, increasing dictionary width from 12 to 48 reduced held-out normalized reconstruction error from **{m(12,2,'nmse'):.4f} to {m(48,2,'nmse'):.4f}** after 32,000 training steps, a **{gain:.1f}% reduction**. However, error from the calibration-optimal single-latent overwrite increased from **{m(12,2,'optimal_edit_nmse'):.4f} to {m(48,2,'optimal_edit_nmse'):.4f}**, or **{increase:.1f}%**. The direction of both changes held for all five seed-index comparisons. Template-like decoder columns could also be inactive when their corresponding generator was present. These results show a dissociation between reconstruction, dictionary geometry, and usability of an individual SAE coordinate in this controlled setting. They do not establish a universal tradeoff or a failure of unrestricted SAE-based editing.

![Main result](figures/02_fixed_budget.png)

### 1. Research question and rationale

The central question was not whether a linear latent space can reconstruct these images: exact reconstruction is known to be possible. Instead, we asked **which dictionary and coefficient-use patterns a trained SAE selects**, and whether good reconstruction is a reliable proxy for source recovery and selective editing.

The setup deliberately excludes nonlinear visual encoding, object motion, semantic ambiguity, and genuine dimension-limited superposition. This makes it a diagnostic baseline. The mathematical existence of a source-aligned solution does not establish that the training objective or optimizer selects it.

### 2. Data and representation

Each 32×32 image is `x = Σᵢ aᵢ gᵢ`, for six nonoverlapping unit-L2 templates. The templates depict a horizontal bar, vertical bar, ring, cross, diagonal, and small block. Each coefficient independently equals zero with probability 0.7; otherwise it is uniform on [0.5, 1]. The population mean coefficient is 0.225 and its variance is approximately 0.124375. Every source combination has nonzero probability. The test set contains an average of {float((data['test']>0).sum(1).mean()):.4f} active generators per image.

Independent fixed datasets contain 65,536 training, 8,192 validation, 8,192 calibration, and 32,768 test images. Validation selects checkpoints; calibration selects editing rules; the test set is used only for evaluation. All seeds share these datasets. Reported standard deviations therefore measure initialization variability, not uncertainty across independently generated datasets. Evaluation is in distribution; no compositional out-of-distribution generalization is claimed.

![Data](figures/01_data.png)

We compute PCA from the training coefficients. With orthonormal rendering matrix P and PCA rotation Q, `h = (a − μ)Q`; the pixel decoder is `x = P(Qh + μ)` in column-vector notation. All six dimensions are retained. This coefficient-space computation is equivalent to pixel-space PCA within the signal span, without materializing every training image. PCA reconstruction maximum absolute error was below 10⁻⁶. Latent squared error equals pixel summed squared error. Because the population covariance is isotropic, PCA axes have no privileged source meaning; empirical covariance fixes a reproducible rotation.

### 3. SAE training and controls

The SAE uses `z = TopK(ReLU(E(h − b_d) + b_e))` and `h_hat = Dz + b_d`. Decoder columns are normalized to unit length, and their gradients are projected onto the tangent space before Adam updates. Decoder directions start isotropically; the encoder is initialized as their transpose. Biases start at zero. Encoder and decoder weights are subsequently independent. There is no auxiliary loss, dead-latent resampling, or source-informed initialization.

The primary grid is N ∈ {{6, 12, 24, 48}} and k ∈ {{1, 2, 3, 4, 6}}, with five seeds each. Training uses 8,000 steps, batch size 256, Adam (β₁=0.9, β₂=0.999), and learning rate 0.001 for the first 80% of steps, followed by linear decay to 0.00005. Batches sample with replacement from the fixed training pool. The same sample-index stream is used across configurations. Checkpoints are evaluated every 500 steps and selected by validation MSE. TopK sets an upper bound: zeroed ReLU entries can yield an actual L0 below k.

After the primary sweep, N ∈ {{12, 24, 48}} at k ∈ {{2, 3}} were rerun for 32,000 steps with the same initialization and sample stream, but a correspondingly longer learning-rate schedule. These 30 runs are reported separately. They were selected to audit the fixed-budget width comparison and the nearby k=3 regime, not to replace unfavorable primary results.

**Attainable controls.** A calibrated linear readout of the raw six-dimensional representation recovers source amplitudes to numerical precision. Oracle source-direction interventions are exact. A source-aligned TopK code is another feasible reference: at k=2 its test reconstruction NMSE is 0.1883 with actual L0 ≈1.462, while the trained extended SAEs obtain 0.0901–0.0415 with actual L0 ≈1.99–2.00. Thus the source-aligned reference is not a matched-actual-L0 optimum and must not be called a lower bound.

### 4. Evaluation and intervention definitions

**Reconstruction NMSE:** mean squared latent-vector error divided by mean squared distance from the training mean. A mean predictor has NMSE approximately 1; zero denotes exact reconstruction. Pixel MSE is also retained in the raw CSVs.

**Source recovery:** optimal one-to-one matching of the six true source directions to active decoder columns, averaged absolute cosine. Values near 1 indicate alignment up to sign. Decoder columns active on fewer than 0.01% of test examples are excluded from matching. This activity filter is an evaluation definition and is not used to tune training. Opposite-sign features can encode absence or contrast; alignment alone does not identify an object-presence detector.

**Predeclared single-latent editor:** for each source, regress each latent activation on that source amplitude using calibration data. Predict its nonnegative activation at target amplitude 0.75, overwrite that one coefficient, and choose the latent with lowest calibration full-image edit error. Freeze this choice for test. No target-image encoding is used.

**Stronger post-sweep audit:** remove the conditional-linear-regression assumption and choose the best nonnegative constant overwrite for each candidate latent directly by calibration edit MSE. If cⱼ is that decoder column in source coordinates, the optimum is `tⱼ = max(0, mean(zⱼ) + cᵢⱼ·mean(a_target − aᵢ)/||cⱼ||²)`. The latent with lowest calibration error is selected. We emphasize this audit in the main figures because it gives the SAE a more favorable single-coordinate intervention. It remains restricted to one fixed latent and one constant overwrite per source/target; it is not an optimum over arbitrary nonlinear editors.

Both editors retain the original reconstruction residual: `h′ = h + D(z′ − z)`. TopK is not reapplied after editing. The target is rendered exactly with only one source amplitude changed. Edit NMSE is pixel summed squared error relative to this target, normalized by the error of making no edit, then averaged equally across six sources. **0 is perfect; 1 matches the no-edit error; values above 1 are worse.** Target-factor error and other-factor error are reported separately. The displayed images clip negative grayscale values for visualization only; metrics are computed on unclipped outputs.

**Additional controls:** a geometry-only edit projects the true source direction onto the best decoder column and is supplied the true current amplitude. Its error is analytically determined by alignment; it is not independent causal evidence. A supervised group editor selects up to three decoder columns by orthogonal matching pursuit, learns a source readout from those activations, and edits along their joint direction. It may require signed coefficient changes and is not evidence for a single recovered coordinate.

### 5. Results

#### 5.1 Wider dictionaries improved reconstruction but worsened fixed-coordinate editing at k=2

Extended runs, mean ± sample SD over five initializations:

{table(extended.query('k==2'),[('nmse','Reconstruction NMSE'),('l0','Actual L0'),('recovery','Source recovery'),('optimal_edit_nmse','Optimal-overwrite edit NMSE')])}

The 12-to-48 width comparison has nearly identical actual L0 (2.000). Reconstruction improved in every seed-index comparison, while edit NMSE worsened in every comparison. With N=48, mean target-factor and collateral edit errors were {m(48,2,'optimal_target_nmse'):.4f} and {m(48,2,'optimal_collateral_nmse'):.4f}, versus {m(12,2,'optimal_target_nmse'):.4f} and {m(12,2,'optimal_collateral_nmse'):.4f} for N=12. The regression-based predeclared editor gives the same qualitative ordering, with errors {m(12,2,'edit_nmse'):.4f}, {m(24,2,'edit_nmse'):.4f}, and {m(48,2,'edit_nmse'):.4f}.

This is not a monotonic law across all widths: in the primary sweep, expanding N=6 to N=12 at k=2 improved both reconstruction and editing. The result is a concrete counterexample to using reconstruction alone as a feature-quality proxy, not a claim that larger dictionaries are generally worse.

#### 5.2 A good write direction did not guarantee a dependable readout

At N=24, k=2, source recovery was {m(24,2,'recovery'):.4f}, yet the best aligned feature was inactive on an average of {100*m(24,2,'best_aligned_miss_rate'):.1f}% of examples in which its source was present. The corresponding rates for N=12 and N=48 were {100*m(12,2,'best_aligned_miss_rate'):.1f}% and {100*m(48,2,'best_aligned_miss_rate'):.1f}%. These averages refer specifically to best-aligned columns; they need not be the columns selected by the editing calibration. All best-aligned columns in these extended k=2 comparisons have positive source orientation.

![Decoder dictionaries](figures/04_dictionaries.png)

Each dictionary example is the median-NMSE seed for its configuration. Source-matching rows select the best active direction per source; the next row shows high-contribution-energy columns not already selected. Many of the latter combine multiple signed image templates. Because sources are spatially disjoint and the pixel decoder is linear, these are directly inspectable template combinations rather than arbitrary semantic labels.

![Activation specificity](figures/06_detection.png)

The scatter plot and conditional activation curve illustrate context-dependent coefficient use. Under TopK competition, a column that draws one recognizable template need not be used whenever that template is present. This is a descriptive account of the observed encoder behavior, not a demonstrated unique causal explanation for every error.

#### 5.3 Group and oracle controls limit the interpretation

For extended N=12,24,48 at k=2, the up-to-three-direction editor obtained edit NMSE {m(12,2,'group3_nmse'):.4f}, {m(24,2,'group3_nmse'):.4f}, and {m(48,2,'group3_nmse'):.4f}. It improves on a single-coordinate overwrite, but does not match the exact raw-space source-direction control. Allowing a richer readout or more directions may improve it further. Information was not lost in the underlying PCA representation.

![Image edits](figures/05_edits.png)

Rows are chosen by a deterministic rule: the first test example among the first 128 with specified object count and target presence, rather than by largest failure. The exact target changes only the top-left horizontal bar. Template amplitude refers to the coefficient of a unit-L2 template, not its maximum pixel value.

#### 5.4 The effect survived alternative target amplitudes

Calibration-optimal single-coordinate edit NMSE at k=2, 32,000 steps:

{sensitivity}

Target 0 removes the source; 0.55, 0.75, and 0.95 lie within the active-amplitude support. The width ordering is the same at all four targets. Each target is calibrated separately without test-target access. This audit was added after the primary sweep and is reported as robustness analysis, not as a preregistered endpoint.

#### 5.5 Training-budget checks and the complete sweep

The central width effect persists at four times the original training budget. Some wider models still improve late: from step 24,000 to 32,000, average validation MSE falls by approximately 0.5%, 1.2%, and 4.0% for N=12,24,48 at k=2. Thus the runs provide a finite-budget result, not proof of a global optimum or full convergence. No auxiliary dead-latent recovery was used; average dead counts at these configurations are {m(12,2,'dead'):.1f}, {m(24,2,'dead'):.1f}, and {m(48,2,'dead'):.1f}.

![Training and density](figures/07_training.png)

![Full sweep](figures/03_sweep.png)

Primary grid, 8,000 steps; mean ± SD:

{table(main,[('nmse','Reconstruction NMSE'),('recovery','Source recovery'),('optimal_edit_nmse','Optimal-overwrite edit NMSE')])}

At k=6, near-perfect reconstruction can coexist with mixed directions because the budget no longer forces use of the generating axes. This is an expected non-identifiability control, not the main empirical discovery. Wider high-k models were less optimized within 8,000 steps and should not be used to rank asymptotic capacity.

All longer-budget results:

{table(extended,[('nmse','Reconstruction NMSE'),('recovery','Source recovery'),('optimal_edit_nmse','Optimal-overwrite edit NMSE')])}

### 6. Interpretation and limits

**Supported conclusion.** In this fixed-template, losslessly encoded toy distribution, trained TopK SAEs can improve reconstruction at the same activation budget while becoming less useful as individual feature coordinates for a specified intervention. Decoder alignment and encoder selectivity must be evaluated separately.

**What was not established.** We did not test object binding, multimodal processing, nonlinear image manifolds, language-model features, or genuine superposition caused by insufficient representation dimension. We did not prove uniqueness of the source dictionary, show an inherent impossibility of SAE editing, or compare all SAE architectures. The two single-coordinate editors are specified operational tests, not exhaustive causal identification procedures. The group editor has greater supervision and capacity and is not a like-for-like single-feature comparison.

Other limitations include a single data-generation seed per split, five initialization seeds, one appearance probability, fixed disjoint templates, and one simplified TopK training recipe. Nonnegative latents can still have signed decoder templates. Source matching allows sign flips, whereas semantic presence detection may not. No pixels outside the known template span can be produced by the linear decoder, so this experiment cannot study spatial artifacts outside that span. Visual shape labels add interpretability for the human reader, but training is mathematically an experiment on six source coefficients.

**Next experiment.** Before introducing binding, test whether this dissociation survives a second independently generated dataset and a different sparse-coding mechanism (e.g. an L1 or threshold-based SAE), matched on actual L0 and reconstruction quality. Then add position variation while retaining exact rendering-based intervention targets. That separates a TopK-specific effect from a broader limitation of using reconstruction to select explanatory features.

### 7. Reproducibility and verification

The deliverable includes training and analysis code, frozen environment versions, all 130 selected checkpoints, fixed datasets, per-run metrics, per-source edits, learning curves, and all plotted figures as PNG/SVG. Training was CPU/float32 with one PyTorch thread and deterministic operations. The primary sweep took approximately 88 seconds of measured script training/evaluation time; the longer sweep approximately 105 seconds, excluding dependency setup, supplementary audits, and figure/report generation.

Numerical checks verify template orthonormality, lossless PCA inversion, latent-to-pixel error isometry, and agreement between direct residual-preserving interventions and the coefficient-space evaluation shortcut. The maximum pixel intervention discrepancy across all runs was approximately 1.2×10⁻⁷. Raw-space source readout error was at numerical precision. Seeds were not discarded because of low recovery or dead features.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.lock.txt
python code/experiment.py --out .
python code/experiment.py --out extended --steps 32000 --widths 12 24 48 --ks 2 3
python code/audit.py . extended
python code/make_report.py
```

The protocol in `code/PROTOCOL.md` was written before the main sweep. The constant-overwrite and target-sensitivity audits were added after inspection of primary results; they do not retrain or select models using test error. Reproduction on other PyTorch/platform versions can change numerical trajectories.

### References and provenance

This is an original toy experiment, not a replication of a published result. The TopK architecture is motivated by [Gao et al., *Scaling and evaluating sparse autoencoders* (2024)](https://arxiv.org/abs/2406.04093); our implementation omits their auxiliary dead-latent training machinery. The conceptual distinction between superposition and basis alignment is discussed in [Elhage et al., *Toy Models of Superposition* (2022)](https://transformer-circuits.pub/2022/toy_model/index.html). These sources motivate the setup; all numerical results above come from the included local runs.
'''
(ROOT/'report_en.md').write_text(report)
body=markdown.markdown(report,extensions=['tables','fenced_code'])
def embed(match):
    path=ROOT/match.group(1)
    return 'src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"'
body=re.sub(r'src="(figures/[^\"]+\.png)"',embed,body)
css='''body{font-family:Georgia,serif;color:#202833;background:#f4f6f8;margin:0;line-height:1.65}main{max-width:1080px;margin:32px auto;padding:50px 64px;background:white;border-top:7px solid #31576f}h1,h2,h3,h4{font-family:Arial,sans-serif;line-height:1.25;color:#193c52}h1{font-size:36px;margin-bottom:14px}h2{font-size:22px;font-weight:normal}h3{margin-top:44px;border-bottom:1px solid #d7dfe6;padding-bottom:10px}h4{margin-top:28px}p,li{font-size:16px}img{width:100%;height:auto;margin:12px 0}table{border-collapse:collapse;width:100%;font-family:Arial,sans-serif;font-size:12px;margin:24px 0}th{background:#eaf0f4;color:#193c52}th,td{padding:9px 7px;border-bottom:1px solid #dce3e9;text-align:right}pre{background:#f0f3f6;padding:18px;overflow:auto}code{font-size:13px}a{color:#225f85}strong{color:#193c52}@media(max-width:700px){main{padding:25px 18px;margin:0}h1{font-size:28px}table{font-size:10px}th,td{padding:5px}}@media print{body{background:white}main{max-width:none;margin:0;padding:0;border:0}h3{break-after:avoid}img,tr{break-inside:avoid}a{color:inherit}}'''
(ROOT/'report_en.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Dictionary Width and Single-Feature Editing in TopK SAEs</title><style>'+css+'</style><main>'+body+'</main></html>')
manifest={}
for p in sorted(ROOT.rglob('*')):
    if p.is_file() and '__pycache__' not in str(p) and p.name!='manifest_sha256.json':
        manifest[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
(ROOT/'manifest_sha256.json').write_text(json.dumps(manifest,indent=2))
print('Wrote 7 figures, English Markdown + standalone HTML, summaries, and manifest.')

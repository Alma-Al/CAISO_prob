"""Read-only figures for the frozen selection / held-out comparison."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS=['bayesian_ar','bayesian_ar_28d','gaussian_process']
NAMES={'bayesian_ar':'Original AR','bayesian_ar_28d':'28-day AR','gaussian_process':'GP'}
POLICIES=['mean_only','original_uncertainty','crps_selected_uncertainty','cost_selected_uncertainty','tuned_reserve']
LABELS=['Mean\nonly','Original\nscenarios','CRPS\nselected','Cost\nselected','Tuned\nreserve']
COLORS=['#8c989e','#738fc1','#3278a1','#6d51a1','#34846d']


def save_stage4_figures(root):
    root=Path(root);p=root/'data/processed/stage4';out=root/'figures/stage4';out.mkdir(parents=True,exist_ok=True)
    choices=pd.read_csv(p/'selection_choices.csv');base=choices[choices.capacity_scale==1].set_index('model').loc[MODELS]
    fig,ax=plt.subplots(figsize=(9,4));x=np.arange(3);w=.34
    ax.bar(x-w/2,base.crps_selected_alpha,w,label='Selected by validation CRPS',color='#3278a1')
    ax.bar(x+w/2,base.cost_selected_alpha,w,label='Selected by validation cost + shortage penalty',color='#6d51a1')
    ax.set(xticks=x,xticklabels=[NAMES[m] for m in MODELS],ylabel='Predictive uncertainty scale',title='Choices frozen before test evaluation');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'selected_uncertainty_scales.png',dpi=180);plt.close(fig)
    calibration=pd.read_csv(p/'validation_distribution_scores.csv').groupby(['model','alpha']).crps_mw.mean().reset_index()
    candidates=pd.read_csv(p/'validation_candidate_daily_metrics.csv');economic=candidates[(candidates.capacity_scale==1)&(candidates.family=='uncertainty')].groupby(['model','value']).total_objective.mean().reset_index().rename(columns={'value':'alpha'})
    frontier=calibration.merge(economic,on=['model','alpha']);fig,axes=plt.subplots(1,3,figsize=(12,4.2))
    for ax,model in zip(axes,MODELS):
        d=frontier[frontier.model==model].sort_values('alpha');ax.plot(d.crps_mw,d.total_objective/1e6,color='#80909b',lw=1)
        ax.scatter(d.crps_mw,d.total_objective/1e6,c=d.alpha,cmap='viridis',s=60)
        for row in d.itertuples():ax.annotate(f'{row.alpha:g}',(row.crps_mw,row.total_objective/1e6),xytext=(4,4),textcoords='offset points',fontsize=8)
        ax.set(title=NAMES[model],xlabel='Validation CRPS (MW)');ax.margins(.2)
    axes[0].set_ylabel('Mean daily cost + shortage penalty (million $)');fig.suptitle('Validation tradeoff across uncertainty scales (numbers = scale)');fig.tight_layout();fig.savefig(out/'validation_scale_tradeoff.png',dpi=180);plt.close(fig)
    summary=pd.read_csv(p/'test_policy_summary.csv');fig,axes=plt.subplots(2,3,figsize=(13,7))
    for col,model in enumerate(MODELS):
        d=summary[(summary.model==model)&(summary.capacity_scale==1)].set_index('policy').loc[POLICIES]
        axes[0,col].bar(np.arange(5),d.operating_cost/1e6,color=COLORS);axes[0,col].set(title=NAMES[model])
        axes[1,col].bar(np.arange(5),d.unmet_mwh,color=COLORS)
        for row in [0,1]:axes[row,col].set(xticks=np.arange(5),xticklabels=LABELS);axes[row,col].tick_params(axis='x',labelsize=7)
    axes[0,0].set_ylabel('Average daily operating cost (million $)');axes[1,0].set_ylabel('Average daily unmet energy (MWh)')
    fig.suptitle('Held-out test: cost and reliability reported separately (base fleet)');fig.tight_layout();fig.savefig(out/'test_cost_and_unmet_energy.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4.5))
    for ax,model in zip(axes,MODELS):
        d=summary[(summary.model==model)&(summary.capacity_scale==1)].set_index('policy').loc[POLICIES]
        for j,(policy,row) in enumerate(d.iterrows()):
            ax.scatter(row.unmet_mwh,row.operating_cost/1e6,color=COLORS[j],s=70,marker=['o','s','^','D','*'][j],label=LABELS[j].replace('\n',' '))
            text={'mean_only':'Mean','original_uncertainty':'Original','crps_selected_uncertainty':'CRPS','cost_selected_uncertainty':'Cost','tuned_reserve':'Reserve'}[policy]
            # Coincident points represent genuinely similar outcomes; legend avoids label collisions.
        ax.set(title=NAMES[model],xlabel='Mean daily unmet energy (MWh)');ax.margins(.25);ax.legend(fontsize=7)
    axes[0].set_ylabel('Mean daily operating cost (million $)');fig.suptitle('Held-out cost–reliability outcomes');fig.tight_layout();fig.savefig(out/'test_cost_reliability.png',dpi=180);plt.close(fig)
    paired=pd.read_csv(p/'test_paired_vs_reserve.csv');fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,model in zip(axes,MODELS):
        d=paired[(paired.model==model)&(paired.metric=='total_objective')]
        for policy,color in [('crps_selected_uncertainty','#3278a1'),('cost_selected_uncertainty','#6d51a1')]:
            g=d[d.policy==policy].sort_values('capacity_scale');ax.plot(g.capacity_scale,g.mean_daily_difference/1e6,marker='o',color=color,label=policy.split('_')[0].upper()+' selected')
        ax.axhline(0,color='#555',lw=1,ls='--');ax.set(title=NAMES[model],xlabel='Capacity / ramp multiplier',xticks=[.9,1,1.1]);ax.legend(fontsize=8)
    axes[0].set_ylabel('Daily penalized cost minus reserve baseline (million $)');fig.suptitle('Held-out sensitivity: below zero favors scenarios, above favors reserve');fig.tight_layout();fig.savefig(out/'test_sensitivity_vs_reserve.png',dpi=180);plt.close(fig)

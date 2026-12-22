import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS={'historical_average':'#89959e','seasonal_naive':'#d47c25','bayesian_ar':'#2378a3','gaussian_process':'#7b4ea3'}


def save_stage3_figures(predictions,probabilistic,scores,summary,uncertainty,folder,root,b_summary):
    out=root/'figures/stage3';out.mkdir(parents=True,exist_ok=True)
    date=predictions.delivery_date.min();day=predictions[predictions.delivery_date==date]
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),sharey=True)
    for ax,model in zip(axes,['bayesian_ar','gaussian_process']):
        d=day[day.model==model].sort_values('timestamp');x=np.arange(len(d))
        ax.fill_between(x,d.lower_95_mw.to_numpy(),d.upper_95_mw.to_numpy(),color=COLORS[model],alpha=.15,label='95% predictive interval')
        ax.fill_between(x,d.lower_80_mw.to_numpy(),d.upper_80_mw.to_numpy(),color=COLORS[model],alpha=.25,label='80% predictive interval')
        ax.plot(x,d.actual_mw,color='#202b31',lw=2,label='Actual demand');ax.plot(x,d.predicted_mw,color=COLORS[model],lw=2,label='Predictive mean')
        ax.set(title=model.replace('_',' '),xlabel='Delivery hour (Pacific)');ax.legend(fontsize=8)
    axes[0].set_ylabel('Demand (MW)');fig.suptitle(f'First validation day: {date}');fig.tight_layout();fig.savefig(out/'gp_vs_ar_forecast.png',dpi=180);plt.close(fig)
    joined=scores.merge(summary,on='model')
    fig,ax=plt.subplots(figsize=(9,5))
    offsets={'historical_average':(8,8),'seasonal_naive':(8,14),'bayesian_ar':(8,-18),'gaussian_process':(8,8)}
    for d in joined.itertuples():
        ax.scatter(d.rmse_mw,d.operating_cost/1e6,color=COLORS[d.model],s=90)
        ax.annotate(d.model.replace('_',' '),(d.rmse_mw,d.operating_cost/1e6),xytext=offsets[d.model],textcoords='offset points',fontsize=9)
    ax.margins(.23);ax.set(xlabel='Validation RMSE (MW)',ylabel='Average daily operating cost (million simulated $)',title='A: predictive accuracy versus scheduling cost');fig.tight_layout();fig.savefig(out/'a_accuracy_vs_cost.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for model,d in probabilistic.groupby('model'):
        g=d.sort_values('timestamp');y=g.actual_mw.to_numpy();coverage=[]
        # Use recorded intervals, including the AR's empirical quantiles.
        coverage=[((y>=g.lower_80_mw)&(y<=g.upper_80_mw)).mean(),((y>=g.lower_95_mw)&(y<=g.upper_95_mw)).mean()]
        axes[0].plot([.8,.95],coverage,marker='o',color=COLORS[model],label=model.replace('_',' '))
    axes[0].plot([.75,1.],[.75,1.],color='#777',ls='--',lw=1,label='Nominal = observed');axes[0].set(xlabel='Nominal interval coverage',ylabel='Observed validation coverage',ylim=(.3,1.02),title='Uncertainty coverage');axes[0].legend(fontsize=8)
    axes[1].bar(uncertainty.model.str.replace('_',' '),uncertainty.crps_mw,color=[COLORS[m] for m in uncertainty.model]);axes[1].set(ylabel='CRPS (MW; lower is better)',title='Probabilistic forecast score')
    fig.tight_layout();fig.savefig(out/'uncertainty_comparison.png',dpi=180);plt.close(fig)
    daily=pd.read_csv(folder/'a_daily_metrics.csv');fig,ax=plt.subplots(figsize=(11,4.5))
    for model,d in daily.groupby('model'):
        ax.plot(pd.to_datetime(d.delivery_date),d.operating_cost/1e6,label=model.replace('_',' '),color=COLORS[model],marker='o',ms=3)
    ax.set(ylabel='Daily operating cost (million simulated $)',title='A: identical validation delivery days');ax.legend(fontsize=8,ncol=2);fig.autofmt_xdate();fig.tight_layout();fig.savefig(out/'a_daily_costs.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharex=True,sharey=True)
    for ax,forecaster in zip(axes,['bayesian_ar','gaussian_process']):
        d=b_summary[b_summary.forecaster==forecaster]
        for row in d.itertuples():
            ax.scatter(row.unmet_mwh,row.operating_cost/1e6,s=70)
            ax.annotate(row.model.replace('uncertainty_','scale ').replace('_',' '),(row.unmet_mwh,row.operating_cost/1e6),xytext=(7,-14) if row.model=='uncertainty_1.5' else (7,9),textcoords='offset points',fontsize=8)
        ax.margins(.25);ax.set(title=forecaster.replace('_',' '),xlabel='Average daily unmet energy (MWh)')
    axes[0].set_ylabel('Average daily operating cost (million simulated $)');fig.suptitle('B: changing uncertainty while holding each model’s mean fixed');fig.tight_layout();fig.savefig(out/'b_uncertainty_comparison.png',dpi=180);plt.close(fig)
    sensitivity=pd.read_csv(folder/'capacity_sensitivity.csv');fig,axes=plt.subplots(1,2,figsize=(11,4))
    for model,d in sensitivity.groupby('model'):
        axes[0].plot(d.capacity_scale,d.operating_cost/1e6,color=COLORS[model],marker='o',label=model.replace('_',' '));axes[1].plot(d.capacity_scale,d.unmet_mwh,color=COLORS[model],marker='o')
    axes[0].set(ylabel='Average daily operating cost (million $)');axes[1].set(ylabel='Average daily unmet energy (MWh)')
    for ax in axes:ax.set(xlabel='Capacity and ramp multiplier',xticks=[.9,1.,1.1])
    axes[0].legend(fontsize=8);fig.suptitle('Four-model fleet sensitivity');fig.tight_layout();fig.savefig(out/'capacity_sensitivity.png',dpi=180);plt.close(fig)

    matched=pd.read_csv(folder/'matched_history_ar_sensitivity.csv').iloc[0]
    rows=[('AR: six months',scores.set_index('model').loc['bayesian_ar','rmse_mw'],summary.set_index('model').loc['bayesian_ar','operating_cost']),
          ('GP: 28 days',scores.set_index('model').loc['gaussian_process','rmse_mw'],summary.set_index('model').loc['gaussian_process','operating_cost']),
          ('AR: 28 days',matched.rmse_mw,matched.operating_cost)]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5));colors=['#2378a3','#7b4ea3','#347963']
    axes[0].bar([r[0] for r in rows],[r[1] for r in rows],color=colors);axes[0].set(ylabel='Validation RMSE (MW)',title='Forecast error')
    axes[1].bar([r[0] for r in rows],[r[2]/1e6 for r in rows],color=colors);axes[1].set(ylabel='Average daily operating cost (million $)',title='Mean-based scheduling cost')
    fig.suptitle('History-window sensitivity: the recent-history AR also improves');fig.tight_layout();fig.savefig(out/'history_window_sensitivity.png',dpi=180);plt.close(fig)

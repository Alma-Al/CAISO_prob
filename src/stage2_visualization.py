import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS={'historical_average':'#87929b','seasonal_naive':'#d9822b','bayesian_ar':'#2378a3'}

def save_stage2_figures(predictions,bayes,daily,summary,folder,root,b_hourly=None):
    out=root/'figures/stage2';out.mkdir(parents=True,exist_ok=True)
    # Preselected first validation day; no cherry-picked best day.
    date=bayes.delivery_date.min();d=bayes[bayes.delivery_date==date].sort_values('timestamp');x=np.arange(len(d))
    fig,ax=plt.subplots(figsize=(10,4.8))
    ax.fill_between(x,d.lower_95_mw.to_numpy(),d.upper_95_mw.to_numpy(),color='#2378a3',alpha=.13,label='95% predictive interval')
    ax.fill_between(x,d.lower_80_mw.to_numpy(),d.upper_80_mw.to_numpy(),color='#2378a3',alpha=.25,label='80% predictive interval')
    ax.plot(x,d.actual_mw,color='#17242b',lw=2,label='Actual demand')
    for model,p in predictions[predictions.delivery_date==date].groupby('model'):
        ax.plot(x,p.predicted_mw.to_numpy(),color=COLORS[model],lw=1.6,ls='--' if model!='bayesian_ar' else '-',label=model.replace('_',' '))
    ax.set(xlabel='Delivery hour (Pacific)',ylabel='Demand (MW)',title=f'Day-ahead forecasts: {date}');ax.legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(out/'bayesian_forecast_example.png',dpi=180);plt.close(fig)
    scores=pd.read_csv(folder/'forecast_metrics.csv').set_index('model');ss=summary.set_index('model')
    fig,ax=plt.subplots(figsize=(8,5))
    for m in scores.index:
        ax.scatter(scores.loc[m,'rmse_mw'],ss.loc[m,'operating_cost']/1e6,color=COLORS[m],s=90)
        ax.annotate(m.replace('_',' '),(scores.loc[m,'rmse_mw'],ss.loc[m,'operating_cost']/1e6),xytext=(6,7),textcoords='offset points',fontsize=9)
    ax.margins(.25);ax.set(xlabel='Validation RMSE (MW)',ylabel='Average daily operating cost (million simulated $)',title='A: forecast error versus realized cost');fig.tight_layout();fig.savefig(out/'a_accuracy_vs_cost.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4))
    for model,g in daily.groupby('model'):
        ax.plot(pd.to_datetime(g.delivery_date),g.operating_cost/1e6,label=model.replace('_',' '),color=COLORS[model],marker='o',ms=3)
    ax.set(ylabel='Daily operating cost (million simulated $)',title='A: paired validation days');ax.legend();fig.autofmt_xdate();fig.tight_layout();fig.savefig(out/'a_daily_costs.png',dpi=180);plt.close(fig)
    u=pd.read_csv(folder/'uncertainty_metrics.csv').iloc[0]
    fig,ax=plt.subplots(figsize=(6,4));ax.bar(['80% interval','95% interval'],[u.coverage_80,u.coverage_95],color='#2378a3',alpha=.8)
    ax.scatter([0,1],[.8,.95],color='#b24936',marker='_',s=650,linewidths=3,label='Nominal coverage');ax.set(ylim=(0,1.05),ylabel='Fraction of validation hours covered',title='Posterior predictive interval coverage');ax.legend();fig.tight_layout();fig.savefig(out/'predictive_coverage.png',dpi=180);plt.close(fig)
    sensitivity=pd.read_csv(folder/'capacity_sensitivity.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for model,g in sensitivity.groupby('model'):
        axes[0].plot(g.capacity_scale,g.operating_cost/1e6,marker='o',label=model.replace('_',' '),color=COLORS[model]);axes[1].plot(g.capacity_scale,g.unmet_mwh,marker='o',color=COLORS[model])
    axes[0].set(ylabel='Average daily operating cost (million $)');axes[1].set(ylabel='Average daily unmet energy (MWh)')
    for ax in axes:ax.set(xlabel='Fleet capacity and ramp multiplier',xticks=[.9,1.,1.1])
    axes[0].legend(fontsize=8);fig.suptitle('Validation sensitivity: costs and penalties fixed');fig.tight_layout();fig.savefig(out/'capacity_sensitivity.png',dpi=180);plt.close(fig)
    if b_hourly is not None:
        summary_b=pd.read_csv(folder/'b_summary.csv').set_index('model')
        fig,ax=plt.subplots(figsize=(8,5))
        for model,d in summary_b.iterrows():
            ax.scatter(d.unmet_mwh,d.operating_cost/1e6,s=90)
            ax.annotate(model.replace('_',' '),(d.unmet_mwh,d.operating_cost/1e6),xytext=(7,7),textcoords='offset points',fontsize=9)
        ax.margins(.25);ax.set(xlabel='Average daily unmet energy (MWh)',ylabel='Average daily operating cost (million simulated $)',title='B: uncertainty changes at a fixed predictive mean');fig.tight_layout();fig.savefig(out/'b_cost_reliability.png',dpi=180);plt.close(fig)

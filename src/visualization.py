import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def save_figures(clean,predictions,schedules,root):
    path=root/'figures';path.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(12,4))
    for label,d in clean.groupby('split',sort=False): ax.plot(d.index,d.demand_mw,label=label,lw=.6)
    ax.set(ylabel='Demand (MW)',title='CAISO system demand and chronological splits');ax.legend();fig.tight_layout();fig.savefig(path/'demand_splits.png',dpi=160);plt.close(fig)
    test=predictions[predictions.split=='validation'];date=test.delivery_date.min();day=test[test.delivery_date==date]
    fig,ax=plt.subplots(figsize=(10,4));actual=day.drop_duplicates('timestamp');ax.plot(actual.timestamp,actual.actual_mw,label='Actual',color='black',lw=2)
    for model,d in day.groupby('model'): ax.plot(d.timestamp,d.predicted_mw,label=model)
    ax.set(ylabel='Demand (MW)',title=f'Validation forecast example: {date} (UTC axis)');ax.legend();fig.autofmt_xdate();fig.tight_layout();fig.savefig(path/'baseline_example.png',dpi=160);plt.close(fig)
    d=schedules[(schedules.split=='validation')&(schedules.model=='seasonal_naive')&(schedules.delivery_date==date)]
    fig,ax=plt.subplots(figsize=(10,4));ax.stackplot(d.hour_index,*[d[n+'_mw'] for n in ['base','mid','peaker']],d.emergency_mwh,labels=['Base','Mid','Peaker','Emergency'],alpha=.8)
    ax.plot(d.hour_index,d.demand_mw,color='black',label='Actual demand');ax.set(xlabel='Delivery hour index',ylabel='MW',title='Illustrative causal redispatch');ax.legend(loc='upper left');fig.tight_layout();fig.savefig(path/'dispatch_example.png',dpi=160);plt.close(fig)

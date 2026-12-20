from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
fp=FontProperties(fname=__import__('os').environ.get('MARS_CJK_FONT','DejaVuSans.ttf'),size=12)
fig,axs=plt.subplots(2,1,figsize=(10.6,5.5),sharex=True)
fig.subplots_adjust(left=.075,right=.96,top=.84,bottom=.14,hspace=.38)
for k,col in zip([86,87,88],['#8697a8','#077b83','#cd4e23']):
    a=np.genfromtxt(f'outputs/texture87/frame{k}.csv',names=True,delimiter=',')
    d=np.genfromtxt(f'outputs/volume{k}/gust_front/dynamics_samples.csv',names=True,delimiter=',')
    assert np.allclose(a['frame']/30,d['t_us']/1e6,atol=1e-6)
    for ax,y in zip(axs,[a['area'],d['sky_mean_opacity']]):
        ax.plot(a['frame']/30,100*y,color=col,lw=2.2,label=f'V8.{k%10}')
for ax,title in zip(axs,['地表纹理明显减弱的区域占比（%）','天空平均不透明度（%）']):
    ax.set_title(title,loc='left',fontproperties=fp)
    ax.set(xlim=(0,10),ylim=(-2,103),xticks=range(11),yticks=[0,25,50,75,100])
    ax.axvspan(156/30,175/30,color='#edb850',alpha=.25)
    ax.grid(axis='y',alpha=.22)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
axs[0].legend(ncol=3,frameon=False,loc='lower right',bbox_to_anchor=(1,1))
fig.text(.073,.93,'同一机位下的沙尘变化',fontproperties=fp,fontsize=17)
fig.text(.075,.025,'黄色区间内，V8.8 的两项指标均低于 5%（5.20 至 5.83 秒）。',fontproperties=fp,fontsize=10)
fig.text(.87,.025,'时间（秒）',fontproperties=fp,fontsize=10)
fig.savefig('outputs/volume88/continuity.png',dpi=120)

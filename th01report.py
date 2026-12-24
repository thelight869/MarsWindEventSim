from th01table import data,codes,Path
d=Path('memory/tasks')
with (d/'th01-report.md').open('w') as f:
 def line(s=''):print(s,file=f)
 line('# IEBCS 五档阈值对照 · MVP01 · 2026-12-21')
 line()
 line('重点时刻为原速 3.0 秒和 7.0 秒，对应 2 ms 慢放的 12.50 秒和 29.17 秒。两种显示使用相同的原始事件。')
 line((d/'th01-intro.md').read_text())
 def table(title,fields):
    line();line('## '+title);line()
    line('|阈值|'+'|'.join(x[0] for x in fields)+'|')
    line('|'+'---:|'*(1+len(fields)))
    for c in codes:
        row=[]
        for _,p,r,m,k in fields:
            value=data[c,p,r,m][k]
            row.append('—' if not value else f'{int(value):,}' if k=='events' else f'{float(value):,.2f}')
        line('|'+f'{float(c):.2f}'+'|'+'|'.join(row)+'|')
 for p,title in [('all','全程事件数'),('gust','第一波前沿 2.7–3.3 秒事件数'),('dense','浓尘 6.8–7.3 秒事件数'),('7s','截至 7.000 秒的最后 33.33 ms 事件数')]:
    table(title,[(name,p,r,'full','events') for name,r in zip(['全画面','近景','石面','石外环带','中央偏上'],['all','near','rock','ring','central'])])
 line()
 line('浓尘半秒内，中央偏上的平均不透明度为 99.79%，对数亮度峰谷差中位数仅 0.01058，97.49% 的像素峰谷差小于 0.05。同期近景中位数为 0.10937。即使调低阈值，中央依然缺少足够的亮度起伏。')
 table('浓尘半秒内的覆盖率和空窗率（%）',[(name,'dense',r,'full','coverage_pct') for name,r in zip(['近景','石面','石外环带','中央偏上'],['near','rock','ring','central'])]+[('中央空窗 '+m,'dense','central',m,'empty_pct') for m in ['full','2ms']])
 for p,r,title in [('all','all','全程全画面'),('gust','near','第一波前沿近景'),('gust','ring','第一波前沿石外环带'),('dense','near','浓尘期间近景')]:
    table(title+'的连通情况',[(name+' '+m,p,r,m,key) for m in ['full','2ms'] for name,key in [('最大块 P95（像素）','p95_largest_size'),('最大块加权占比 %','weighted_largest_pct'),('空窗 %','empty_pct')]])
 line();line((d/'th01-method.md').read_text())

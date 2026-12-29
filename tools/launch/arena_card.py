"""Public numerical training display, drawn only on the existing results feed."""
from functools import lru_cache
import json
import time
from PIL import Image, ImageDraw, ImageFont
from tools.launch.decision_chat import BOLD, FONT


@lru_cache(maxsize=24)
def face(size, digits):
    return ImageFont.truetype(BOLD if digits else str(FONT), size)


def render(d):
    im = Image.new('RGB',(1920,1080),'#11131D')
    draw = ImageDraw.Draw(im)
    mint, gold, white, gray = '#79EFCA', '#FFCC66', '#F6F6F4', '#ADB6CC'
    def text(x,y,s,size,color=white,digits=False,anchor='lm'):
        draw.text((x,y),s,font=face(size,digits),fill=color,anchor=anchor)
    def box(x,y,w,h,fill='#202637',rad=24):
        draw.rounded_rectangle((x,y,x+w,y+h),radius=rad,fill=fill)
    streamer=d.get('character')=='character_streamer'
    text(120,82,('STREAMER' if streamer else 'BULL')+'    /    AI    ARENA',41,mint,True)
    text(1800,82,'危险 5     /     仅离线学习',36,gray,False,'rm')
    draw.line((120,138,1800,138),fill='#3C455D',width=2)
    phase=d['phase']
    if streamer and d.get('mode')=='wave20_only':
        label={'prepare':'准备训练','fit':'双首领训练','ready':'训练完成',
               'stopped':'训练停止','fallback':'训练中断'}.get(phase,'双首领训练')
        text(120,210,'网络主播  ·  仅第 20 波  ·  '+label,65)
        elapsed=max(0,int(d['elapsed']))
        text(1800,212,f'{elapsed//60:02d}:{elapsed%60:02d}',72,gold,True,'rm')
        fraction=max(0.,min(1.,d['progress']))
        box(120,286,1680,20,'#353E55',10)
        if fraction>.001:
            box(120,286,round(1680*fraction),20,mint,10)
        text(120,351,f"每局最多 90 秒    /    轮换 7 组奖励参数    /    训练预算 {d['seconds_budget']/60:g} 分钟",34,gray)
        text(1800,351,f'{fraction:.1%}',43,mint,True,'rm')
        rows=[('模拟第 20 波',f"{d['episodes']:,}"),
              ('模拟通过率',f"{d.get('clear_rate',0):.2%}"),
              ('训练速度（局 / 秒）',f"{d.get('starts_per_s',0):,.0f}"),
              ('击败双首领',f"{d.get('boss_finishes',0):,}"),
              ('存活至倒计时结束',f"{d.get('timer_clears',0):,}"),
              ('每分钟实际受伤次数',f"{d.get('hits_per_minute',0):.2f}")]
        for i,(title,val) in enumerate(rows):
            x,y=120+(i%3)*568,403+(i//3)*188
            box(x,y,544,166)
            text(x+36,y+45,title,34,gray)
            text(x+36,y+113,val,58,gold if i in (1,3) else white,True)
        a,b=d.get('first_block'),d.get('last_block')
        if a and b:
            text(120,828,f"每组 {a['episodes']:,} 局    /    首组通过率 {a['clear_rate']:.2%}    /    最近一组 {b['clear_rate']:.2%}",36,mint)
        text(120,910,'沿用实战装备，随机首领方位。模拟结果仅反映训练过程。',32,gray)
        text(120,966,'本轮不训练商店，实战模型保持不变。',32,gray)
        return im
    title={'prepare':'公牛  ·  准备训练','fit':'公牛  ·  交换奖励参数',
           'test':'公牛  ·  对比模型','check':'公牛  ·  复测模型','sweeps':'网络主播  ·  预警闪避训练',
           'income':'网络主播  ·  静止收益与商店留款',
           'ready':'公牛  ·  模型已锁定','fallback':'公牛  ·  沿用已验证模型'}[phase]
    if streamer:
        title=title.replace('公牛','网络主播')
        if phase=='income' and 'campaign_wave' in d:
            title='网络主播  ·  20 波连续模拟'
        if phase=='prepare':
            title='网络主播  ·  商店策略训练'
        if phase=='fit' and d.get('elite_fit'):
            title='网络主播  ·  精英与首领训练'
    text(120,210,title,74)
    elapsed=max(0,int(d['elapsed']))
    text(1800,212,f'{elapsed//60:02d}:{elapsed%60:02d}',78,gold,True,'rm')
    fraction=max(0.,min(1.,d['progress']))
    box(120,286,1680,20,'#353E55',10)
    if fraction>0.001:
        box(120,286,round(1680*fraction),20,mint,10)
    waves=d.get('waves','7 至 9')
    attack=d.get('objective') in ('attack_income_finish_v1','attack_income_finish_v2')
    campaign=streamer and phase in ('income','ready') and 'campaign_wave' in d
    if campaign:
        text(120,351,'固定模型    /    商店按实战价格结算    /    阵亡即结束，单波测试单独统计',35,gray)
    elif attack:
        speed=f"    /    {d['starts_per_s']:,.0f} 个起点/秒" if d.get('starts_per_s') else ''
        text(120,351,f"进攻与收益    /    第 {waves} 波    /    训练 {d['workers']} 线程{speed}",35,gray)
    else:
        text(120,351,f'数值模拟     /     第 {waves} 波     /     预计约 5 分钟',35,gray)
    text(1800,351,f'{100*fraction:.0f}%',43,mint,True,'rm')
    goal=f"   /   目标 {d['target']/1e4:g} 万" if d.get('target') else ''
    training='训练起始局面' if streamer else '模拟训练局数'
    for i,(name,val) in enumerate([(training+goal,f"{d['episodes']:,}"),
                                    ('已训练参数组合',f"{d['completed']} / {d.get('profiles',9)}"),
                                    ('已测试模型',f"{d['tested']} / {d.get('models_count',1+d.get('profiles',9))}")]):
        x=120+i*568
        box(x,405,544,162)
        text(x+40,450,name,32 if not i and goal else 37,gray)
        text(x+40,520,val,62,gold if i==0 else white,True)
    linked=phase in ('income','ready') and 'linked_stage' in d
    if campaign:
        count=d['campaign_count']
        wave=d['campaign_wave']
        text(120,636,f"连续模拟   {count} 局    /    最多 20 波    /    每波另测 {d['campaign_checks']} 局",36,mint)
        text(1800,636,f'已测试 {wave} / 20 波',34,gold,False,'rm')
        box(120,692,1680,153,'#1B2832')
        metrics=[('连续模拟存活' if wave<20 else '连续模拟通关',f"{d['campaign_alive']} / {count}"),
                 ('最多通过波数',str(d['campaign_best'])),
                 ('平均通过波数',f"{d['campaign_mean']:.1f}"),
                 ('第 20 波单测通过',d.get('campaign_final','等待测试'))]
        for i,(label,value) in enumerate(metrics):
            x=330+i*420
            text(x,737,label,32,gray,False,'mm')
            text(x,798,value,48,gold if i==0 else white,False,'mm')
        if phase=='ready' and 'last_after' in d:
            n=d['last_trials']
            text(120,953,f"上局阵亡波次单测    第 {d['last_wave']} 波    /    通过次数    上轮 {d['last_before']} / {n}    →    选用 {d['last_after']} / {n}",30,gold)
        elif phase=='ready':
            text(120,953,f"后期测试 {d['late_count']} 局    /    10 秒存活率 {d['late_checked']:.1%}    /    前 8 波静止收益 {d['linked_income']:.1f}",30,gray)
    elif linked:
        stage=d['linked_stage']
        names={'train':'训练','test':'新模型复测','previous':'上轮模型复测','late':'高波次生存检查','ready':'选用模型'}
        text(120,636,f"{names[stage]}    /    连续 {d['linked_wave']} 波    /    {d['sequences']} 组移动与留款组合",36,mint)
        if stage=='ready':
            text(1800,636,f"第 5–7 波留款上限   {d['reserve']}",34,gold,False,'rm')
        if d.get('linked_wave'):
            box(120,692,1680,153,'#1B2832')
            metrics=[('平均静止收益',f"{d['linked_income']:.1f}"),('平均总收入',f"{d['linked_cash']:.1f}"),
                     ('连续模拟存活率',f"{d['linked_alive']:.1%}"),('商店测试选建筑',f"{d.get('shop_structures',0)} 次")]
            for i,(label,value) in enumerate(metrics):
                x=330+i*420
                text(x,737,label,32,gray,False,'mm')
                text(x,798,value,48,gold if i==0 else white,False,'mm')
        if stage=='ready':
            text(120,953,f"后期测试   {d['late_count']} 局   /   10 秒存活率   {d['late_checked']:.1%}",33,gray)
    elif phase=='fit':
        s,h,m=d['reward']
        text(120,636,f"第 {d['index']} 组   /   第 {d['generation']} 代   /   {d['horizon']} 秒模拟",36,mint)
        if attack:
            strike='进攻' if 'damage_ratio' in d else '击杀'
            text(1800,636,f"{strike} {s:g}    拾取 {1-s:g}    总收入 {m:g}    后期存活 {h:g}",32,gray,False,'rm')
        else:
            text(1800,636,f"权重    生存 {s:g}    生命 {h:g}    材料 {m:g}    击杀 {1-m:g}",32,gray,False,'rm')
    elif phase=='sweeps':
        text(120,636,'用实战预警轨迹练习闪避',37,mint)
        text(120,756,f"受击前局面   {d['sweep_cases']}    /    留出局面   {d['sweep_checks']}    /    模拟   {d['sweep_trials']:,} 次",40,white)
    elif phase=='prepare':
        text(120,660,'正在载入已验证的模型和战斗样本',40,mint)
    elif phase=='fallback':
        text(120,660,'本轮未完成验证，将使用上次保存的模型',39,gold)
    elif 'survival' in d:
        label='选用模型' if phase=='ready' else '候选模型' if phase=='check' else '当前最高分'
        if streamer and d.get('pairs'):
            label+=f"    /    {d['pairs']:,} 组配对"
        if 'unhurt' in d:
            text(120,636,f"{label}   /   10 秒模拟   /   受击前 {d['contact_cases']} 个局面避伤率 {d['unhurt']:.1%}",32,mint)
        else:
            text(120,636,f'{label}    /    10 秒模拟    /    统一评分',37,mint)
        if 'relative' in d:
            text(1800,636,f"较上轮模型   {d['relative']:+.2%}",36,gold,False,'rm')
    else:
        text(120,660,'使用相同的起始局面对比模型',40,mint)
    if 'survival' in d and not linked and not campaign and phase not in ('fallback','sweeps'):
        score='本代平均奖励' if phase=='fit' else '对比得分'
        values=[(score,f"{d['utility']:.4f}"),('模拟存活率',f"{d['survival']:.2%}"),
                ('平均剩余生命',f"{d['hp']:.1f}"),('平均材料',f"{d['wallet']:.1f}"),('平均击杀',f"{d['kills']:.1f}")]
        box(120,692,1680,153,'#1B2832')
        for i,(title,val) in enumerate(values):
            x=288+336*i
            text(x,737,title,32,gray,False,'mm')
            text(x,798,val,48,gold if not i else white,True,'mm')
    if streamer and 'shop_trials' in d:
        shop=f"商店    {d['shop_trials']:,} 次模拟    /    留出 {d['shop_test']} 组    /    较攻略 {d['shop_delta']:+.4f}"
        if d.get('shop_gpus'):
            shop=f"商店 {d['shop_gpus']} GPU    {d['shop_offers']:,} 报价 · {d['shop_trials']/1e8:.2f} 亿次采样    /    留出 {d['shop_test']} 组    /    较攻略 {d['shop_delta']:+.4f}"
        if d.get('shop_previous') is not None:
            shop+=f"    /    较上轮 {d['shop_previous']:+.5f}"
        if 'shop_accepted' in d:
            shop+='    /    采用新模型' if d['shop_accepted'] else '    /    保留上轮'
        size=32
        while size>24 and draw.textlength(shop,font=face(size,False))>1680:
            size-=1
        text(120,894,shop,size,mint)
        audit=d.get('replay_mae') if phase in ('test','check','sweeps','income') else None
        if audit:
            label=f"实战回放  {d['replay_windows']} 段  ·  5 秒平均绝对误差     失血 {audit[0]:.1f}     击杀 {audit[2]:.1f}     材料 {audit[3]:.1f}"
            if campaign and d.get('position_error'):
                a,b=d['position_error']
                label=f"逐帧回放  {d['replay_aligned']} 段    /    5 秒位置误差    {a:.1f} → {b:.1f} 游戏单位"
            text(120,953,label,30,gray)
        else:
            if 'income' in d and phase!='sweeps' and not linked:
                text(120,953,f"静止收益   {d['income']:.2f} 材料 / 局",33,gray)
            if 'damage_ratio' in d and not linked and phase!='sweeps':
                text(555,953,f"有效伤害比   {d['damage_ratio']:.1%}",33,gray)
            elif phase=='fit' and 'shot_cost' in d:
                text(555,953,f"弹幕受击惩罚   {d['shot_cost']:g}",33,gray)
            elif 'shot_hits' in d and not linked:
                text(555,953,f"弹幕受击   {d['shot_hits']:.2f} 次 / 局",33,gray)
    text(1800,953,'实战使用固定模型，权重不变',33,gray,False,'rm')
    return im


def latest(session):
    try:
        path=session/'arena-progress.json'
        if time.time()-path.stat().st_mtime>35:
            return None
        return render(json.loads(path.read_text())).tobytes('raw','BGRX')
    except (OSError,ValueError,TypeError,KeyError,IndexError):
        return None

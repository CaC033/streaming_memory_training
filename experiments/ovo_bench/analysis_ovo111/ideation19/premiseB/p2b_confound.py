
import sys, numpy as np
sys.argv=['x','results/r111/lvb','r111']
src=open('p2_att.py').read(); src=src[:src.index("print(f'# 任务 2")]
exec(src)
from scipy.stats import spearmanr
def polyres(y,G,deg=3):
    t=np.linspace(-1,1,G); A=np.vander(t,deg+1); c=np.linalg.lstsq(A,y,rcond=None)[0]; return y-A@c
out={}
for nm in ('own_vs_oth_sims','own_att_own_sim','oth_att_own_sim','oth_att_oth_sim'):
    out[nm]=[]
for q in Q:
    G=q['G']; ro=q['rao'].mean(0); rx=q['rax'].mean(0); so=q['RS']['own']['gt']; sx=q['RS']['oth']['gt']
    out['own_vs_oth_sims'].append(spearmanr(so,sx)[0])
    P=lambda y: polyres(y,G)
    out['own_att_own_sim'].append(spearmanr(P(ro),P(so))[0]); out['oth_att_own_sim'].append(spearmanr(P(rx),P(so))[0]); out['oth_att_oth_sim'].append(spearmanr(P(rx),P(sx))[0])
print('题内 Spearman，均值 [按视频自助 95%]（全部层平均注意力，去模板，正确选项文字）')
print('- 本视频 sim 残差 vs 别的视频 sim 残差（同一题文字，位置引起的共同起伏）:', fmt(boot(np.array(out['own_vs_oth_sims']))))
print('再从注意力残差和 sim 残差里各去掉组序号的三次多项式后：')
for k in ('own_att_own_sim','oth_att_own_sim','oth_att_oth_sim'): print('-',k, fmt(boot(np.array(out[k]))))
print('- 差 own_att_own_sim − oth_att_own_sim', fmt(boot(np.array(out['own_att_own_sim'])-np.array(out['oth_att_own_sim']))))


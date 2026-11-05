
p = 'REPORT.md'; s = open(p).read()
old = "Cross-model: only 35B minus 8B on oracle question-first is significant (-0.41 [-0.77,-0.09]); 9B vs 8B n.s. on oracle question-first (-0.18)."
new = ("Cross-model (CI excludes 0): 35B minus 8B on oracle question-first -0.41 [-0.77,-0.09]; 35B minus 8B on random 25% -0.55 [-1.18,-0.05]; "
       "9B minus 8B on oracle video-first -0.36 [-0.68,-0.05]; 9B minus 8B on random 25% -0.59 [-1.09,-0.14]. All other cross-model differences n.s. (e.g. 9B minus 8B on oracle question-first -0.18 [-0.50,0.18]).")
assert old in s; s = s.replace(old, new); open(p, 'w').write(s); print('fixed')


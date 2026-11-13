import sys, json, time; sys.path.insert(0, '.')
from vript_zip import open_zip
t = time.time(); z = open_zip('vript_long_videos_clips/clips_1_of_1095.zip'); names = z.namelist(); print(len(names), names[:5], round(time.time() - t, 1))
cm = [n for n in names if n.endswith('_cut_meta.json')]; print(len(cm), cm[:2])
d = json.loads(z.read(cm[0])); print(type(d), str(d)[:800])

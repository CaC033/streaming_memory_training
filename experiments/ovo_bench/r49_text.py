"""r49_text.py (ovo-49): transforms of the ovo-18 record text.
  nohead(txt)      : ovo-21 'notime' - only the line-start 'From mm:ss to mm:ss: ' removed (in-body times stay)
  notime_all(txt)  : line-start span AND every in-body video time removed (mm:ss / h:mm:ss in any form: 'At 36:25,', '(07:50)',
                     '20:00-25:18:', 'from X to Y', 'at X and Y', bare 'X ' at sentence start, any leftover token)
  timeclauses(txt) : each line keeps its line-start span plus only the sentences that contain an in-body video time; other sentences dropped
On-screen clock readings are CONTENT and are kept: quoted ("22:58."), after time/timer/clock/scoreboard words in the same clause
('time displayed as 22:55', 'timer counts from 1:55 to 7:50'), or followed by 'left' / 'minutes' / 'remaining' / 'AM' / 'PM' / '.digit'.
"""
import re
HEAD = re.compile(r'^(From \d+:\d+ to \d+:\d+: )(.*)$')
T = r'\d{1,3}:\d{2}(?::\d{2})?'
TOK = re.compile(r'(?<![\d:.])' + T + r'(?![\d:])')
KEEP_PRE = re.compile(r'(?i)(?:\b(?:time|timer|clock|scoreboard|countdown)\b[^.;!?]{0,40}?(?:displayed as|displays|showing|shows?|reads|indicates(?: the time as)?|counts?(?: down)? from|counting(?: down)? from|at|as|from|to|of)\s*"?\s*$)|"$')
KEEP_POST = re.compile(r'(?i)^(?:\s*(?:left|minutes?|mins?|remaining|a\.?m\.?|p\.?m\.?)\b|\.\d|")')

def _mark(body):
    """replace content-clock tokens by placeholders; return text and list of kept tokens"""
    kept = []
    def rep(m):
        pre = body[max(0, m.start() - 60):m.start()]; post = body[m.end():m.end() + 15]
        if KEEP_PRE.search(pre) or KEEP_POST.search(post):
            kept.append(m.group(0)); return '\x00%d\x00' % (len(kept) - 1)
        return m.group(0)
    return TOK.sub(rep, body), kept

def _unmark(s, kept): return re.sub('\x00(\\d+)\x00', lambda m: kept[int(m.group(1))], s)

TT = T + r'(?:\s*(?:to|–|-|and|until|through)\s*' + T + r')?'
SB = r'(?:(?<=^)|(?<=[.;!?"\)] ))'          # sentence / clause boundary
P_RANGEHEAD = re.compile(SB + r'\s*' + T + r'\s*[–-]\s*' + T + r'\s*:\s*')
P_PAREN = re.compile(r'\s*\(\s*' + TT + r'\s*\)')
P_INIT = re.compile(SB + r'\s*(?:At|By|From|Until|Around|After|Before|Starting at|Beginning at|Between)\s+' + TT + r'\s*,?\s*')
P_MID = re.compile(r'\s*\b(?:at|by|from|until|around|after|before|starting at|beginning at|to|between)\s+' + TT + r'\b')
P_BARE = re.compile(SB + r'\s*' + TT + r'\s*:?\s+')
P_ANY = re.compile(r'(?<![\d:.])' + T + r'(?![\d:])')

def _tidy(s):
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'\s+([,.;:!?])', r'\1', s)
    s = re.sub(r'([,;])\s*([,;.])', r'\2', s)
    s = re.sub(r'^[\s,;:–-]+', '', s)
    s = re.sub(r'\(\s*\)', '', s)
    s = re.sub(r'\b(and|then|but|while),\s', r'\1 ', s)
    s = re.sub(r'(^|[.!?]"?\s+)([a-z])', lambda m: m.group(1) + m.group(2).upper(), s)
    return s.strip()

def body_notime(body):
    s, kept = _mark(body)
    for P in (P_RANGEHEAD, P_PAREN, P_INIT):
        s = P.sub(' ' if P is not P_PAREN else '', s)
    s = P_MID.sub('', s)
    s = P_BARE.sub(' ', s)
    s = P_ANY.sub('', s)
    return _unmark(_tidy(s), kept)

def video_times(body):
    s, kept = _mark(body); return TOK.findall(s), kept

def nohead(txt):
    return '\n'.join(HEAD.match(l)[2] if HEAD.match(l) else l for l in txt.split('\n') if l.strip())

def notime_all(txt):
    out = []
    for l in txt.split('\n'):
        if not l.strip(): continue
        m = HEAD.match(l); b = m[2] if m else l
        out.append(body_notime(b))
    return '\n'.join(o for o in out if o)

SENT = re.compile(r'(?<=[.!?;])\s+|\s+(?=' + T + r'\s*[–-]\s*' + T + r'\s*:)')
def timeclauses(txt):
    out = []
    for l in txt.split('\n'):
        if not l.strip(): continue
        m = HEAD.match(l); h, b = (m[1], m[2]) if m else ('', l)
        s, kept = _mark(b)
        keep = [x for x in SENT.split(s) if x and TOK.search(x)]
        out.append((h + _unmark(' '.join(keep), kept)).rstrip())
    return '\n'.join(out)


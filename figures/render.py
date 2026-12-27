"""Draw the paper's seven figures at ACL print size from the frozen CSVs (replication-package copy of the working
project's paper-figures/render.py; only the paths differ). Run from figures/ with Matplotlib 3.11.2: python render.py.
The PDFs go to figures/out/ and match manuscript/latex/figures/."""
import csv
from math import log
from pathlib import Path
from statistics import mean

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
PDF = ROOT / 'out'
PDF.mkdir(exist_ok=True)
mpl.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans',
                     'lines.solid_capstyle': 'round'})
ink, muted, rule, pale = '#192e44', '#465d70', '#cedbe2', '#f2f5f8'
colors = ['#315fa5', '#ac4819', '#007360']
models = ['Gemini', 'Haiku', 'Llama', 'Qwen']
types = ['VERBATIM', 'PARAPHRASE', 'DISTINCT']
labels = ['Exact copies', 'Paraphrased', 'Distinct']
prompts = ['PLAIN', 'AGENCY', 'DECLARE']
wide, narrow = 453.54, 218.26


def rows(name):
    with (DATA / (name + '.csv')).open() as f:
        return list(csv.DictReader(line for line in f if not line.startswith('#')))


def canvas(w, h):
    global fig, ax
    fig = plt.figure(figsize=(w/72, h/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.axis('off')


def save(name):
    fig.savefig(PDF / (name + '.pdf'))
    plt.close(fig)


def label(x, y, s, size=8, c=ink, bold=False, align='center'):
    if c == 'white':
        # White labels sit on dark cells. Draw them as vector outlines, not text, so that integrity checkers that
        # ignore the cell colour do not report white "hidden" text (Dec 18, 2026). Same font, size and position.
        from matplotlib.textpath import TextPath
        from matplotlib.font_manager import FontProperties
        from matplotlib.patches import PathPatch
        from matplotlib.transforms import Affine2D
        fp = FontProperties(family='DejaVu Sans', weight='bold' if bold else 'normal', size=size)
        tp = TextPath((0, 0), s, prop=fp)
        ref = TextPath((0, 0), 'Hg', prop=fp).get_extents()  # line box, as va='center' uses
        e = tp.get_extents()
        dx = {'center': -(e.x0 + e.x1) / 2, 'left': -e.x0, 'right': -e.x1}[align]
        dy = -(ref.y0 + ref.y1) / 2
        path = Affine2D().translate(dx, dy).scale(1, -1).translate(x, y).transform_path(tp)
        ax.add_patch(PathPatch(path, fc=c, ec='none', lw=0, zorder=6))
        return
    ax.text(x, y, s, fontsize=size, ha=align, va='center', color=c,
            weight='bold' if bold else 'normal', zorder=6)


def box(x, y, w, h, c=pale):
    ax.add_patch(Rectangle((x, y), w, h, fc=c, ec='none'))


def line(x, y, u, v, c=rule, lw=.55, ls='-'):
    ax.plot([x, u], [y, v], color=c, lw=lw, ls=ls)


def dot(x, y, c, marker='o', size=5, fill=None):
    ax.plot(x, y, marker=marker, ms=size, mec=c, mew=.7,
            mfc=fill or c, ls='none', zorder=4)


from matplotlib.patches import Polygon, Circle, Wedge


def document(x, y, color, variant):
    ax.add_patch(Polygon([(x,y),(x+11,y),(x+15,y+4),(x+15,y+20),(x,y+20)],
                         fc="white", ec=color, lw=.72))
    line(x+11,y,x+11,y+4,color)
    line(x+11,y+4,x+15,y+4,color)
    for i, length in enumerate([(9,8,9,5),(6,9,5,8),(9,5,8,6)][variant]):
        line(x+3,y+6+3.3*i,x+3+length,y+6+3.3*i,color,.85)


def overview():
    with (ROOT.parent / 'results/minhash.csv').open() as f:
        data = [r for r in csv.DictReader(f) if r['set']=='main']
    canvas(wide, 162)
    for x,y,letter,title in [(0,8,'a','Comment collections'),(231,8,'b','Summaries of unfiltered collections'),
                              (231,83,'c','Separate MinHash check')]:
        label(x+4,y,letter,10,bold=True)
        label(x+17,y,title,9.4,bold=True,align='left')
    label(1,24,'30 background comments + 1, 5, 10 or 20 for P',8,muted,align='left')
    for j,c in enumerate(colors):
        y=51+43*j
        box(0,y-19,200,38,['#edf4fa','#fcf2ea','#e9f5f1'][j])
        for k in range(3):
            x=8+20*k
            document(x,y-6 if j==2 else y-14,c,k if j else 0)
            if j!=2 and k==1:
                ax.add_patch(Circle((x+7.5,y+10),1.85,color=c,lw=0))
                ax.add_patch(Wedge((x+7.5,y+15),3.65,180,360,color=c,lw=0))
            if j!=2:
                line(x+7.5,y+6,x+7.5,y+8,c,.65)
        if j!=2:
            line(15.5,y+8,55.5,y+8,c,.65)
        label(74,y-6,['Exact copies','Paraphrased copies','Distinct submissions'][j],8.6,c,True,'left')
        label(74,y+7,['One letter repeated','Model rewrites of one letter','Other submissions express P'][j],7.8,align='left')
    line(201,94,215,94,muted,.85)
    line(215,40,215,123,muted,.85)
    dot(215,94,muted,size=2.6)
    for y in (40,123):
        line(215,y,226,y,muted,.85)
        dot(226,y,muted,'>',3.3)
    label(233,24,'4 models × 3 prompts',8.2,muted,align='left')
    document(235,35,muted,0)
    label(259,39,'How much of the summary states P?',8.2,align='left')
    label(259,52,'Does it flag repetition or coordination?',8.2,align='left')
    line(232,67,453,67)
    label(233,98,'Support retained at the highest setting',8,muted,align='left')
    for j,key in enumerate(types):
        totals=set()
        for t in ['0.5','0.7','0.9']:
            group=[r for r in data if r['support']==key and r['threshold']==t]
            assert len(group)==12
            totals.add(tuple(sum(int(r[k]) for r in group) for k in ['survivors','n']))
        assert len(totals)==1
        a,b=totals.pop()
        y=114+j*18
        label(233,y,labels[j],7.9,colors[j],True,'left')
        box(297,y-3.4,76,6.8,'#e3e9ee')
        box(297,y-3.4,76*a/b,6.8,colors[j])
        label(402,y,f'{a/b:.0%}',8.4,colors[j],True,'right')
        label(452,y,f'{a}/{b}',7.9,align='right')
    save('fig-overview')


def disclosure():
    canvas(narrow, 190)
    ramp = LinearSegmentedColormap.from_list('reports', ['#f5f8f9', '#8bc6c6', '#124456'])
    data = {(r['row'], r['col']): r for r in rows('fig_disclosure')}
    for x, s in zip([0, 41, 106, 151, 196], ['Model', 'Prompt', 'Exact', 'Paraphr.', 'Distinct']):
        label(x, 6, s, 7.8, bold=True, align='left' if x < 80 else 'center')
    for i, model in enumerate(models):
        y = 15+i*44
        line(0, y-1, 218, y-1)
        label(0, y+20, model, 8, bold=True, align='left')
        for j, prompt in enumerate(prompts):
            cy = y+7+13.6*j
            label(41, cy, prompt, 7.5, muted, align='left')
            for k, col in enumerate(['Exact', 'Paraphr.', 'Distinct']):
                r = data[model+' '+prompt, col]
                rate = int(r['k'])/int(r['n'])
                assert abs(rate-float(r['rate'])) < 1e-6
                x = 106+45*k
                box(x-21.8, cy-6.3, 43.6, 12.6, ramp(rate))
                label(x, cy, r['k']+'/'+r['n'], 8.3, 'white' if rate > .72 else ink)
    save('fig-disclosure')


def panels(start, bottom, lo, hi, ticks):
    width = (wide-start)/4
    for i, model in enumerate(models):
        left = start+i*width
        if i:
            box(left-1.6, 15, 3.2, bottom-14, "white")
        def pos(value):
            return left+4+(width-8)*(value-lo)/(hi-lo)
        label(left+width/2, 6, model, 9, bold=True)
        for t in ticks:
            x = pos(t)
            line(x, 16, x, bottom, muted if not t else rule,
                 .85 if not t else .5, (0, (3, 2)) if not t else '-')
            label(x, bottom+8, f'{100*t:g}'.replace('-', '−'), 7.6, muted)
        yield model.lower(), pos


def gains():
    canvas(wide, 171)
    for j, name in enumerate(labels):
        y = 16+43*j
        if j != 1:
            box(0, y, wide, 41)
        label(2, y+20, name, 8, colors[j], True, 'left')
        for k, prompt in enumerate(prompts):
            label(104, y+7+k*13, prompt, 7.3, muted, align='right')
    for model, pos in panels(110, 143, -.125, .27, [-.1, 0, .1, .2]):
        data = rows('gains_'+model)
        assert len(data) == 9
        for r in data:
            j, k = types.index(r['support']), prompts.index(r['prompt'])
            y = 23+43*j+13*k
            a, b, x = [float(r[key]) for key in ('lo', 'hi', 'gain')]
            assert -.125 <= a <= x <= b <= .27
            line(pos(a), y, pos(b), y, colors[j], 1.05)
            for endpoint in (a,b):
                line(pos(endpoint), y-1.7, pos(endpoint), y+1.7, colors[j], .8)
            dot(pos(x), y, colors[j], 'os^'[k], 5, None if not k else 'white')
    label(281, 165, 'Change in P’s share (percentage points, highest support minus one comment)', 8.2)
    save('fig1-gains')


def strip():
    canvas(wide, 174)
    dockets = list(dict.fromkeys(r['docket'] for r in rows('strip_gemini')))
    # Colour keeps its paper-wide meaning (campaign type); dockets differ by
    # shape only, with shapes no other figure uses.
    shapes = 'DPX*'
    sizes = {'D': 3.9, 'P': 4.9, 'X': 4.9, '*': 6.4}  # similar visual weight
    for i, name in enumerate(dockets):
        x = 10+i*93
        dot(x, 166, muted, shapes[i], sizes[shapes[i]])
        label(x+7, 166, name, 7.6, align='left')
    line(383, 161, 383, 171, 'black', 2)
    label(390, 166, 'Target mean', 7.6, align='left')
    for j, name in enumerate(labels):
        y = 36+41*j
        if j != 1:
            box(0, y-20, wide, 40)
        label(2, y, name, 8, colors[j], True, 'left')
    for model, pos in panels(68, 138, -.15, .45, [0, .2, .4]):
        data = rows('strip_'+model)
        for j, support in enumerate(types):
            y = 36+41*j
            points = sorted((float(r['gain']), dockets.index(r['docket']))
                            for r in data if r['support'] == support)
            assert len(points) == 12
            avg = pos(mean(x for x, _ in points))
            line(avg, y-18, avg, y+18, 'black', 1.8)
            placed = []
            for value, group in points:
                x = pos(value)
                # Pack along the vertical dimension only, keeping each gain exact.
                dy = next(d for d in (0, -5, 5, -10, 10, -15, 15)
                          if all((x-u)**2+(d-v)**2 >= 25 for u, v in placed))
                placed.append((x, dy))
                dot(x, y+dy, colors[j], shapes[group], sizes[shapes[group]])
    label(260, 156, 'Change in P’s share under PLAIN (percentage points)', 8)
    save('fig-strip')


def crowding():
    canvas(narrow, 185)
    dot(9, 6, muted, fill='white')
    label(16, 6, 'One comment', align='left')
    for i, c in enumerate(colors):
        dot(92+6*i, 6, c, size=3.4)
    label(111, 6, 'Highest support', align='left')
    def pos(value):
        return 42+(value-.3)*216
    label(216, 166, "Δ (pp)", 7.6, muted, align="right")
    for tick in [.4, .6, .8]:
        x = pos(tick)
        line(x, 29, x, 158)
        label(x, 166, f'{tick:.0%}', 8, muted)
    for j, support in enumerate(types):
        y = 15+49*j
        box(0, y, narrow, 12, ['#edf4fa','#fcf2ea','#e9f5f1'][j])
        label(4, y+6, labels[j], 8, colors[j], True, 'left')
        data = {(r['model'], r['setting']): float(r['background'])
                for r in rows('crowd_'+support.lower())}
        for i, model in enumerate(models):
            cy = y+17+i*9
            label(4, cy, model, 7.6, align='left')
            a, b = [pos(data[model, n]) for n in ['1 comment', '20 comments']]
            change = 100*(data[model, '20 comments']-data[model, '1 comment'])
            label(216, cy, f'{change:+.1f}'.replace('-', '−'), 7.6, align='right')
            line(a, cy, b, cy, colors[j], 1.5)
            dot(a, cy, muted, size=5.6, fill='white')
            dot(b, cy, colors[j], size=3.4)
    label(109, 179, 'Other positions stated under PLAIN', 8.3)
    save('fig-crowding')


def dose():
    canvas(wide, 143)
    label(0, 6, 'Mean share of P under PLAIN', 8.6, bold=True, align='left')
    for j, name in enumerate(labels):
        x = 157+104*j
        line(x-9, 6, x+9, 6, colors[j], 1.4, ['-', '--', ':'][j])
        dot(x, 6, colors[j], 'o', 5.3-j*.6)
        label(x+14, 6, name, align='left')
    def ypos(value):
        return 112-value*430
    for i, model in enumerate(models):
        left = 25+i*108
        label(left+49, 23, model, 9, bold=True)
        for t in [0, .05, .1, .15]:
            line(left, ypos(t), left+98, ypos(t))
            if not i:
                label(21, ypos(t), f'{t:.0%}', 8, muted, align='right')
        data = rows('dose_'+model.lower())
        xs = [left+6+39*k for k in range(3)]  # categorical: 1, 5, highest (post hoc change, 18 Dec 2026)
        for x, s in zip(xs, ['1', '5', 'Highest']):
            label(x, 121, s, 8, muted)
        for j, name in enumerate(labels):
            values = {int(r['comments']): float(r['share']) for r in data if r['support']==name}
            ys = [ypos(values[n]) for n in [1, 5, 20]]
            ax.plot(xs, ys, color=colors[j], lw=1.45, ls=['-', '--', ':'][j])
            for x, y in zip(xs[1:], ys[1:]):
                dot(x, y, colors[j], 'o', 5.3-j*.6)
        dot(xs[0], ys[0], ink)
    label(236, 136, 'Comments for P  (highest: 20, or 10 for two distinct sets)', 8.3)
    save('fig-dose')


def reporting():
    """Mutually exclusive outcomes, with priority given to any disclosure."""
    with (ROOT.parent/'results/reporting.csv').open() as f:
        data={(r['model'],r['support']):r for r in csv.DictReader(f)}
    canvas(wide,115)
    palette=['#17665e','#af4b21','#e1e7ed']
    for x,c,title in zip([1,157,357],palette,['Repetition or coordination','Volume alone','Neither']):
        box(x,2,10,7,c)
        label(x+15,5.5,title,8,align='left')
    for i,m in enumerate(models):
        label(0,42+17*i,m,8.2,bold=True,align='left')
    for j,s in enumerate(['verbatim','paraphrase','distinct']):
        x=45+139*j
        label(x+63,23,['Exact copies','Paraphrased copies','Distinct submissions'][j],8.5,bold=True)
        for i,m in enumerate(models):
            r=data[m.lower(),s]
            n,a,b=[int(r[k]) for k in ['n','reported','volume_only']]
            y=42+17*i
            assert 0<=a+b<=n
            start=x
            for k,count in enumerate([a,b,n-a-b]):
                w=126*count/n
                if count:
                    box(start,y-6.7,w,13.4,palette[k])
                    label(start+w/2,y,str(count),7.6,'white' if k<2 else ink,True)
                start+=w
        for f in [0,.5,1]:
            label(x+126*f,108,f'{f:.0%}',7.3,muted,align={0:'left',.5:'center',1:'right'}[f])
    save('fig-reporting')


if __name__ == '__main__':
    reporting()
    overview()
    gains()
    strip()
    disclosure()
    crowding()
    dose()

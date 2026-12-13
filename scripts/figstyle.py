"""Shared figure style: scales every piece of text in a figure by FONT_SCALE at save time
(tick labels, titles, labels, legends, annotations, colourbar labels), then re-lays-out:
grid-based figures get tight_layout; figure-level footers (fig.text near the bottom) wrap at the
figure edge and move below the lowest axes so they never overlap axis labels or legends.
Import after matplotlib. Env FIGSTYLE_FONT_SCALE overrides the default 2.0 (Ren, 2026-12-13: fonts ~2x)."""
import os, warnings, matplotlib
from matplotlib.figure import Figure
from matplotlib.text import Text
K=float(os.environ.get('FIGSTYLE_FONT_SCALE','2.0'))
_orig=Figure.savefig
def _is_cbar(ax): return hasattr(ax,'_colorbar') or ax.get_label()=='<colorbar>'
def _scale(fig):
    fig.canvas.draw()
    ticks={}
    for ax in fig.axes:
        for nm,axis in (('x',ax.xaxis),('y',ax.yaxis)):
            tl=[t for t in axis.get_ticklabels() if t.get_text()]
            if tl: ticks[(id(ax),nm)]=(ax,nm,tl[0].get_fontsize())
    seen=set()
    for t in fig.findobj(Text):
        if id(t) in seen: continue
        seen.add(id(t)); t.set_fontsize(t.get_fontsize()*K)
    for ax,nm,s in ticks.values(): ax.tick_params(axis=nm,labelsize=s*K)
    feet=[t for t in fig.texts if t.get_position()[1]<0.12]
    for t in fig.texts: t.set_wrap(True)
    main=[a for a in fig.axes if not _is_cbar(a)]
    if main and all(a.get_subplotspec() is not None for a in main) and fig.get_layout_engine() is None:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for t in feet: t.set_visible(False)
            fig.tight_layout()
            for t in feet: t.set_visible(True)
    if feet:
        r=fig.canvas.get_renderer(); H=fig.bbox.height
        low=min(a.get_tightbbox(r).y0 for a in fig.axes)/H
        for t in fig.legends: low=min(low,t.get_window_extent(r).y0/H)
        y=low-0.02
        for t in sorted(feet,key=lambda t:-t.get_position()[1]):
            t.set_y(y); t.set_va('top'); y-=t.get_window_extent(r).height/H+0.01
def savefig(self,*a,**kw):
    if not getattr(self,'_figstyle_done',False):
        _scale(self); self._figstyle_done=True
    kw.setdefault('bbox_inches','tight')
    return _orig(self,*a,**kw)
Figure.savefig=savefig

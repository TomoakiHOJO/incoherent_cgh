"""Figure styling and manifests shared by the sampling study reports."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

static_font=Path('/tmp/cgh_NotoSansJP_Regular.ttf')
windows_font=Path('/mnt/c/Windows/Fonts/NotoSansJP-VF.ttf')
if not static_font.exists() and windows_font.is_file():
    instantiateVariableFont(TTFont(str(windows_font)),{'wght':400},inplace=True).save(static_font)
if static_font.is_file():
    font_manager.fontManager.addfont(str(static_font))
# Mac/Linux development must not require the WSL Windows-font mount.
available_fonts={font.name for font in font_manager.fontManager.ttflist}
font_family=next((name for name in ('Noto Sans JP','Noto Sans CJK JP','Hiragino Sans',
                                  'Hiragino Kaku Gothic ProN','Yu Gothic','IPAexGothic')
                  if name in available_fonts),'DejaVu Sans')
plt.rcParams.update({'font.family':font_family,'text.color':'black','axes.labelcolor':'black',
                     'xtick.color':'black','ytick.color':'black','font.size':14,'axes.spines.top':False,
                     'axes.spines.right':False,'savefig.facecolor':'white'})


class Report:
    def __init__(self,folder,kind):
        folder=folder.resolve()
        self.folder,self.kind=folder,kind
        self.assets=folder/'figures';self.assets.mkdir(exist_ok=True)
        self.slides=[]
    def slide(self,title,subtitle='',notes=''):
        s=dict(title=title,text=[],images=[],tables=[],notes=notes)
        if subtitle:self.text(s,subtitle,64,114,1152,60,22)
        self.slides.append(s);return s
    def text(self,s,text,x,y,w,h,size=22,bold=False,align='left'):
        s['text'].append(dict(text=text,x=x,y=y,w=w,h=h,size=size,bold=bold,align=align))
    def table(self,s,rows,x,y,widths,height=48,size=21):
        s['tables'].append(dict(rows=rows,x=x,y=y,widths=widths,rowHeight=height,fontSize=size))
    def image(self,s,array,name,x,y,w=170,h=None,cmap='gray',lo=0,hi=1):
        if isinstance(array,Path):array=np.load(array)
        filename=name+'.png'
        value=plt.get_cmap(cmap)(np.clip((array-lo)/(hi-lo),0,1))
        Image.fromarray(np.uint8(value*255)).save(self.assets/filename)
        s['images'].append(dict(file=filename,x=x,y=y,w=w,h=h or w))
    def figure(self,s,name,fig,x=64,y=180,w=1152,h=440):
        fig.savefig(self.assets/(name+'.png'),dpi=160,bbox_inches='tight',pad_inches=.15)
        plt.close(fig)
        s['images'].append(dict(file=name+'.png',x=x,y=y,w=w,h=h))
    def finish(self):
        result=dict(kind=self.kind,folder=str(self.folder),assets=str(self.assets),slides=self.slides)
        (self.folder/'slide_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        return result


def equation(report,slide,name,text,*,y=200,height=130,size=28):
    fig,ax=plt.subplots(figsize=(12,1.6));ax.axis('off')
    ax.text(.5,.5,text,fontsize=size,ha='center',va='center',color='black')
    report.figure(slide,name,fig,y=y,h=height)

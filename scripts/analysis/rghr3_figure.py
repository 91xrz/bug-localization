"""Generate a two-panel static scientific figure from the audited paired estimates."""
from html import escape
from xml.etree import ElementTree

from rghr3_tables import STATS, DOC, read, seal, check

BLACK = "#152e40"
GRAY = "#4f6574"
BLUE = "#255d9e"
GREEN = "#087863"
RUST = "#b74129"
GRID = "#d4dfe6"


def render(ab, abc, stress):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="658" viewBox="0 0 1280 658" role="img">',
           '<title>筛选测试路径对 HyRER 的影响</title>',
           '<desc>左侧展示开发集 AB 与 ABC 的分层配对区间。右侧展示外部 ABC 在不同目标群体的增量。</desc>',
           '<rect width="1280" height="658" fill="white"/>',
           '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif">']
    def text(x,y,body,size=16,color=BLACK,anchor="start",weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
                   f'font-weight="{weight}">{escape(str(body))}</text>')
    def line(x,y,xx,yy,color=GRID,width=1):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{xx}" y2="{yy}" stroke="{color}" stroke-width="{width}"/>')
    def dot(x,y,color,rad=5):
        svg.append(f'<circle cx="{x}" cy="{y}" r="{rad}" fill="{color}"/>')
    def num(v):
        return f"{v:+.2f}".replace("-","−")
    text(35,46,"排除测试文件的收益取决于定位任务",29,weight=700)
    text(35,80,"相对冻结 NoF 的 MAP@10 变化，单位为百分点。两图横轴范围不同。",17,GRAY)
    line(35,102,1245,102,BLACK,1.5)
    line(662,126,662,580,GRID,1.25)
    text(35,140,"开发集  ·  400 条报告",21,weight=700)
    for i,(label,color) in enumerate([("AB",BLUE),("ABC",GREEN)]):
        x=40+i*83
        line(x,172,x+20,172,color,2.3)
        dot(x+10,172,color,4.2)
        text(x+27,178,label,15,color,weight=700)
    text(214,178,"线段为项目内分层配对 95% 区间",15,GRAY)
    text(695,140,"外部项目  ·  UnionClip 的 ABC",21,weight=700)
    text(695,178,"按原始标注中是否包含测试目标分组",15,GRAY)
    def lx(v):
        return 263+81*v
    for tick in (-1,0,1,2,3):
        x=lx(tick)
        line(x,201,x,540,GRAY if tick==0 else GRID,1.5 if tick==0 else 1)
        text(x,563,str(tick).replace("-","−"),14,GRAY,"middle")
    for i,(key,label) in enumerate([("FilterB","仅过滤 B"),("FilterBoth","再过滤 AB"),
            ("RemoveAll","移除图中测试节点"),("UnionPlainClip","固定标尺，无图"),
            ("UnionClip","固定标尺，有图")]):
        y=230+i*70
        text(35,y+5,label,16,BLACK,weight=700 if key=="UnionClip" else 400)
        for j,source in enumerate((ab,abc)):
            t={**source["primary"],**source["followup"]}[key+"-NoF"]
            low,high=[100*z for z in t["ci95_project_stratified_bootstrap"]]
            mid=100*t["delta"]
            check(-1.2<low<=mid<=high<3.8,"Unexpected range")
            color=(BLUE,GREEN)[j]
            yy=y-11+j*22
            line(lx(low),yy,lx(high),yy,color,2.4)
            for end in (low,high):
                line(lx(end),yy-4,lx(end),yy+4,color,1.7)
            dot(lx(mid),yy,color)
            text(626,yy+5,num(mid),15,color,"end",600)
    def rx(v):
        return 1133+21*v
    for v in (-12,-8,-4,0,2):
        x=rx(v)
        line(x,201,x,540,GRAY if not v else GRID,1.5 if not v else 1)
        text(x,563,str(v).replace("-","−"),14,GRAY,"middle")
    for i,(split,title) in enumerate([("lca","Long Code Arena"),("bb","BeetleBox")]):
        groups=stress[split]["stages"]["ABC"]["groups"]
        text(696,214+172*i,title,16,BLACK,weight=700)
        for j,(group,name) in enumerate([("all","全部"),("no_test","无测试目标"),("with_test","有测试目标")]):
            v=100*groups[group]["methods"]["UnionClip"]["delta"]["MAP@10"]
            color=GREEN if v>0 else RUST
            y=242+172*i+39*j
            text(696,y+5,f'{name}  {groups[group]["n"]}',15,GRAY)
            line(rx(0),y,rx(v),y,color,12)
            text(1242,y+5,num(v),15,color,"end",600)
    line(35,590,1245,590)
    text(35,621,"开发集反复用于探索。外部两组曾用于既往研究，分组标签只供评价。正式测试集未参与本轮实验。",16,GRAY)
    svg.append("</g></svg>")
    raw=("\n".join(svg)+"\n").encode()
    ElementTree.fromstring(raw)
    return raw


if __name__ == "__main__":
    seal(DOC/"scope.svg",render(read(STATS/"paired.json")["validation_AB"],
          read(STATS/"paired_abc.json")["validation_ABC"],read(STATS/"stress_c.json")))

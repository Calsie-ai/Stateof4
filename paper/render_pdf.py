from pathlib import Path
import re
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent/"output/pdf/Stateof4_Research_Paper_Draft.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)
FONTS = Path("/usr/share/fonts/truetype/dejavu")
for name, file in [("Serif","DejaVuSerif.ttf"),("SerifBold","DejaVuSerif-Bold.ttf"),("SerifItalic","DejaVuSerif-Italic.ttf"),("Sans","DejaVuSans.ttf"),("SansBold","DejaVuSans-Bold.ttf")]:
    pdfmetrics.registerFont(TTFont(name,str(FONTS/file)))
pdfmetrics.registerFontFamily("Serif",normal="Serif",bold="SerifBold",italic="SerifItalic",boldItalic="SerifBold")
pdfmetrics.registerFontFamily("Sans",normal="Sans",bold="SansBold",italic="Sans",boldItalic="SansBold")
NAVY=colors.HexColor("#14253D")
TEXT=colors.HexColor("#222A33")
MUTED=colors.HexColor("#4E5D70")
GRID=colors.HexColor("#D5DDE6")
ACCENT=colors.HexColor("#136C77")
body=ParagraphStyle("Body",fontName="Serif",fontSize=10.1,leading=14.1,spaceAfter=7.5,textColor=TEXT,allowWidows=0,allowOrphans=0)
title=ParagraphStyle("Title",fontName="SansBold",fontSize=22,leading=27,textColor=NAVY,spaceAfter=13)
author=ParagraphStyle("Author",fontName="SansBold",fontSize=13.0,leading=17,textColor=NAVY,spaceAfter=5)
meta=ParagraphStyle("Meta",fontName="Sans",fontSize=9,leading=12.5,textColor=MUTED,spaceAfter=7)
h1=ParagraphStyle("Section",fontName="SansBold",fontSize=14,leading=18,textColor=NAVY,spaceBefore=14,spaceAfter=7,keepWithNext=True)
h2=ParagraphStyle("Subsection",fontName="SansBold",fontSize=11,leading=14.5,textColor=ACCENT,spaceBefore=9,spaceAfter=5,keepWithNext=True)
cell=ParagraphStyle("Cell",fontName="Sans",fontSize=8.0,leading=10.3,textColor=TEXT,wordWrap=None)
head=ParagraphStyle("Header",parent=cell,fontName="SansBold",textColor=colors.white)
ref=ParagraphStyle("Reference",parent=body,fontSize=9,leading=12,spaceAfter=5)
WIDTH=A4[0]-98
def fmt(s):
    # Escape literal angle brackets, then render basic Markdown spans.
    s=escape(s)
    s=re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)",lambda m:f'<link href="{m[2]}" color="#136C77">{m[1]}</link>',s)
    s=re.sub(r"\*\*([^*]+)\*\*",r"<b>\1</b>",s)
    s=re.sub(r"`([^`]+)`", r"<font name='Sans'>\1</font>", s)
    return s

def table_data(lines):
    data=[[z.strip() for z in l.strip().strip("|").split("|")] for l in lines]
    data=[data[0],*data[2:]]
    n=len(data[0]); assert all(len(r)==n for r in data)
    # Give long policy/module or interpretation columns more room.
    weights=[]
    for i in range(n):
        lens=sorted(len(row[i]) for row in data)
        maxlen=max(lens)
        weights.append(max(8,min(35,maxlen)))
    widths=[WIDTH*w/sum(weights) for w in weights]
    # Minimum width for small numeric headers
    minimum=38 if n>=5 else 47
    fixed=[max(minimum,w) for w in widths]
    excess=sum(fixed)-WIDTH
    if excess>0:
        flexible=sum(max(0,x-minimum) for x in fixed)
        fixed=[x-excess*max(0,x-minimum)/flexible for x in fixed] if flexible else [WIDTH/n]*n
    t=Table([[Paragraph(fmt(x),head if j==0 else cell) for x in row] for j,row in enumerate(data)],colWidths=fixed,repeatRows=1,hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),NAVY),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F1F5F8")]),
        ("LINEBELOW",(0,0),(-1,0),.5,NAVY),
        ("LINEBELOW",(0,-1),(-1,-1),.6,GRID),
        ("LEFTPADDING",(0,0),(-1,-1),6),
        ("RIGHTPADDING",(0,0),(-1,-1),6),
        ("TOPPADDING",(0,0),(-1,-1),5),
        ("BOTTOMPADDING",(0,0),(-1,-1),5),
    ]))
    return t
lines=(ROOT/"manuscript.md").read_text().splitlines()
story=[]; i=0; references=False; first=True
while i<len(lines):
    line=lines[i].strip()
    if not line: i+=1; continue
    if line.startswith("# "):
        story.append(Paragraph(fmt(line[2:]),title)); first=True;i+=1;continue
    if line.startswith("## "):
        if line=="## References": references=True
        story.append(Paragraph(fmt(line[3:]),h1)); first=False;i+=1;continue
    if line.startswith("### "):
        story.append(Paragraph(fmt(line[4:]),h2));i+=1;continue
    if line.startswith("|"):
        group=[]
        while i<len(lines) and lines[i].strip().startswith("|"):
            group.append(lines[i].strip());i+=1
        story.append(Spacer(1,3));story.append(table_data(group));story.append(Spacer(1,9));continue
    group=[line];i+=1
    while i<len(lines) and lines[i].strip() and not lines[i].startswith(("#","|")):
        group.append(lines[i].strip());i+=1
    joined=" ".join(group)
    style=ref if references else (author if first and joined=="**Sajan Giri**" else meta if first else body)
    story.append(Paragraph(fmt(joined),style))

def page(c,doc):
    w,h=A4
    c.saveState()
    c.setStrokeColor(GRID);c.setLineWidth(.6)
    c.line(49,h-34,w-49,h-34)
    c.setFont("Sans",8)
    c.setFillColor(MUTED)
    c.drawString(49,h-24,"STATEOF4  |  RESEARCH MANUSCRIPT")
    c.drawRightString(w-49,h-24,"AUTHOR REVIEW DRAFT")
    c.line(49,39,w-49,39)
    c.drawString(49,25,"Sajan Giri  •  22 December 2026")
    c.drawRightString(w-49,25,f"{doc.page}")
    c.restoreState()

doc=SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=49,leftMargin=49,topMargin=50,bottomMargin=51,
    title="Stateof4: Explicit Temporal Transitions for Spatial Activity Gating and Video Understanding",
    author="Sajan Giri",subject="Author-review research manuscript")
doc.build(story,onFirstPage=page,onLaterPages=page)
print(OUT)

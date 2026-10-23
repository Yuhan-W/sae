"""Paginated A4 PDF edition of the experimental report."""
from pathlib import Path
import html,re
import markdown,matplotlib
from bs4 import BeautifulSoup,NavigableString
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,KeepTogether,PageBreak,CondPageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor,white
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent.parent
TITLE='Dictionary Width and Single-Feature Editing in TopK SAEs'
SUBTITLE='A Controlled Experiment with Six Grayscale Image Generators'
OLD='Sparse Reconstruction Is Not the Same as Feature Recovery'
OLD_SUB='A controlled grayscale-image study of TopK sparse autoencoders'
for name in ['report_en.md','report_en.html','code/make_report.py']:
    p=ROOT/name
    p.write_text(p.read_text().replace(OLD,TITLE).replace(OLD_SUB,SUBTITLE))

fonts=Path(matplotlib.get_data_path())/'fonts/ttf'
for name,file in [('Body','DejaVuSans.ttf'),('Bold','DejaVuSans-Bold.ttf'),('Italic','DejaVuSans-Oblique.ttf'),('Mono','DejaVuSansMono.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Bold',italic='Italic',boldItalic='Bold')
INK=HexColor('#263544');BLUE=HexColor('#214c67');MUTED=HexColor('#627381');LINE=HexColor('#d9e2e9')
W,H=A4;M=48;CW=W-2*M
styles={
 'body':ParagraphStyle('body',fontName='Body',fontSize=9.6,leading=14.1,textColor=INK,spaceAfter=8,allowWidows=0,allowOrphans=0),
 'title':ParagraphStyle('title',fontName='Bold',fontSize=24,leading=29,textColor=BLUE,spaceAfter=12),
 'subtitle':ParagraphStyle('subtitle',fontName='Body',fontSize=12,leading=17,textColor=MUTED,spaceAfter=13),
 'h3':ParagraphStyle('h3',fontName='Bold',fontSize=13.2,leading=18,textColor=BLUE,spaceBefore=15,spaceAfter=9,keepWithNext=True),
 'h4':ParagraphStyle('h4',fontName='Bold',fontSize=10.5,leading=15,textColor=BLUE,spaceBefore=12,spaceAfter=7,keepWithNext=True),
 'caption':ParagraphStyle('caption',fontName='Body',fontSize=8,leading=11,textColor=MUTED,spaceAfter=12),
 'cell':ParagraphStyle('cell',fontName='Body',fontSize=7.7,leading=11,textColor=INK),
 'head':ParagraphStyle('head',fontName='Bold',fontSize=7.7,leading=11,textColor=BLUE),
 'code':ParagraphStyle('code',fontName='Mono',fontSize=7,leading=11,textColor=INK,spaceAfter=2),
}

def clean(s):
    return s.replace('\u2011','-').replace('\u2013','-').replace('\u2014','-').replace('\u2212','-').replace('\u00a0',' ')

def inline(node):
    if isinstance(node,NavigableString):return html.escape(clean(str(node)))
    content=''.join(inline(c) for c in node.children)
    if node.name in ['strong','b']:return '<b>'+content+'</b>'
    if node.name in ['em','i']:return '<i>'+content+'</i>'
    if node.name=='code':return '<font name="Body" color="#214c67">'+content+'</font>'
    if node.name=='a':return '<a href="'+html.escape(node.get('href',''),quote=True)+'" color="#25658a">'+content+'</a>'
    if node.name=='br':return '<br/>'
    return content

class Doc(SimpleDocTemplate):
    def afterFlowable(self,f):
        if isinstance(f,Paragraph) and f.style.name in ['h3','h4']:
            text=f.getPlainText();key=f'bookmark-{self.seq.nextf("bookmark")}'
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text,key,level=0 if f.style.name=='h3' else 1,closed=False)

def footer(c,doc):
    c.saveState()
    if doc.page>1:
        c.setFont('Body',7.2);c.setFillColor(MUTED)
        c.drawString(M,H-29,'TOPK SAE EXPERIMENT | DICTIONARY WIDTH AND FEATURE EDITING')
        c.setStrokeColor(LINE);c.line(M,H-36,W-M,H-36)
    c.setStrokeColor(LINE);c.line(M,37,W-M,37)
    c.setFont('Body',7.5);c.setFillColor(MUTED)
    c.drawString(M,24,'Controlled grayscale-image study | 22 September 2026')
    c.drawRightString(W-M,24,str(doc.page));c.restoreState()

captions={
 '02_fixed_budget.png':'Fixed k=2, 32,000 steps. Points are individual initializations; bars show mean ± sample SD. Lower reconstruction error coexists with higher calibrated single-coordinate edit error.',
 '01_data.png':'Six unit-norm rendering templates and examples with different numbers of active sources. Position and template shape are fixed; presence and amplitude vary independently.',
 '04_dictionaries.png':'Decoder columns rendered in pixel space. Red denotes positive and blue negative contributions. Source matches and additional active columns are shown for median-reconstruction runs.',
 '06_detection.png':'A decoder column aligned with a source can be inactive when that source is present. The right panel conditions on the number of competing objects.',
 '05_edits.png':'Selective editing examples: only the top-left horizontal bar should change. Grayscale previews clip negative values; the signed error map and all reported metrics use unclipped outputs.',
 '07_training.png':'Validation learning curves and held-out reconstruction error by source count. Wider runs still improve late; these are finite-budget results.',
 '03_sweep.png':'All 100 primary runs, averaged over five initializations per cell. The reconstruction color scale is logarithmic; the other scales are linear.',
}

soup=BeautifulSoup(markdown.markdown((ROOT/'report_en.md').read_text(),extensions=['tables','fenced_code']),'html.parser')
story=[];figure=0
for el in soup.children:
    if isinstance(el,NavigableString):continue
    if el.name in ['h1','h2']:
        story.append(Paragraph(inline(el),styles['title' if el.name=='h1' else 'subtitle']))
    elif el.name in ['h3','h4']:
        story.append(PageBreak() if el.get_text().startswith('7. Reproducibility') else CondPageBreak(100))
        story.append(Paragraph(inline(el),styles[el.name]))
    elif el.name=='p' and el.find('img'):
        src=el.find('img')['src'];path=ROOT/src;figure+=1
        iw,ih=PILImage.open(path).size
        width=CW;height=width*ih/iw
        if height>440:width*=440/height;height=440
        im=Image(str(path),width=width,height=height);im.hAlign='CENTER'
        cap=Paragraph(f'<b>Figure {figure}.</b> '+captions[path.name],styles['caption'])
        story.append(KeepTogether([Spacer(1,5),im,Spacer(1,6),cap]))
        if figure==1:story.append(PageBreak())
    elif el.name=='p':
        if el.get_text().strip()=='All longer-budget results:':story.append(PageBreak())
        ps=styles['body']
        if el.get_text().strip() in ['All longer-budget results:','Primary grid, 8,000 steps; mean ± SD:','Extended runs, mean ± sample SD over five initializations:','Calibration-optimal single-coordinate edit NMSE at k=2, 32,000 steps:']:
            ps=ParagraphStyle('tablelead',parent=styles['body'],keepWithNext=True)
        story.append(Paragraph(inline(el),ps))
    elif el.name=='table':
        rows=[]
        for ri,tr in enumerate(el.find_all('tr')):
            rows.append([Paragraph(inline(td),styles['head' if ri==0 else 'cell']) for td in tr.find_all(['th','td'])])
        n=len(rows[0])
        widths=([24,24]+[(CW-48)/(n-2)]*(n-2)) if n>=5 else [CW/n]*n
        table=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT',splitByRow=1)
        table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),HexColor('#eaf0f4')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,0),(-1,0),.6,LINE),('ROWBACKGROUNDS',(0,1),(-1,-1),[white,HexColor('#f8fafb')]),('LINEBELOW',(0,-1),(-1,-1),.5,LINE)]))
        story.extend([KeepTogether([table,Spacer(1,12)]) if len(rows)<=8 else table])
        if len(rows)>8:story.append(Spacer(1,12))
    elif el.name=='pre':
        lines=el.get_text().strip().splitlines()
        story.append(KeepTogether([Paragraph(html.escape(clean(line)),styles['code']) for line in lines]+[Spacer(1,10)]))

pdf=ROOT/'report_en.pdf'
doc=Doc(str(pdf),pagesize=A4,rightMargin=M,leftMargin=M,topMargin=49,bottomMargin=49,
    title=TITLE,author='Controlled SAE Experiment',subject=SUBTITLE,pageCompression=1)
doc.build(story,onFirstPage=footer,onLaterPages=footer)
reader=PdfReader(pdf)
assert all(abs(float(p.mediabox.height)-H)<.1 for p in reader.pages)
assert all(abs(float(p.mediabox.width)-W)<.1 for p in reader.pages)
print('Created',pdf,'pages:',len(reader.pages))
for i,p in enumerate(reader.pages):print(i+1,len(p.extract_text()),p.extract_text()[:90].replace('\n',' | '))

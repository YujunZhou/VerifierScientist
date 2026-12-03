"""Build an independent, editable research deck and a same-layout PDF preview."""
from pathlib import Path
import os
import json
import math
import textwrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ['MPLCONFIGDIR'] = str(HERE / '.mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import fitz
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_AUTO_SIZE

D = json.loads((HERE / 'slide_data.json').read_text())
ASSETS = HERE / 'figures'
ASSETS.mkdir(exist_ok=True)
TEAL = '028090'
INK = '263238'
GRAY = '667378'
LIGHT = 'E8F3F3'
LINE = 'DCE3E5'
RED = 'BB635E'
ORANGE = 'B97C39'
BLUE = '598AAA'
WHITE = 'FFFFFF'
SANS = '/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf'
BOLD = '/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf'
SERIF = '/usr/share/fonts/liberation-serif/LiberationSerif-Regular.ttf'
fonts = {k: fitz.Font(fontfile=p) for k,p in [('sans',SANS),('bold',BOLD),('serif',SERIF)]}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.labelcolor':'#'+INK,'text.color':'#'+INK,
                     'xtick.color':'#'+GRAY,'ytick.color':'#'+GRAY,
                     'axes.edgecolor':'#BFC9CD','axes.titleweight':'bold','axes.titlesize':14,
                     'savefig.facecolor':'white'})

def savefig(fig,name):
    fig.savefig(ASSETS / (name+'.png'), dpi=240, facecolor='white')
    fig.savefig(ASSETS / (name+'.pdf'), facecolor='white')
    plt.close(fig)

def lineplots(name, keys, titles, ylim, figsize):
    fig, axes = plt.subplots(1,len(keys),figsize=figsize)
    axes=np.atleast_1d(axes)
    for ax,key,title,yl in zip(axes,keys,titles,ylim):
        for mode,color,label in [('outcome-only',RED,'Completion reward only'),('oracle',TEAL,'Completion + human-rule reward')]:
            rows=D['rl'][mode]; x=[r['step'] for r in rows]; y=[r[key]*100 for r in rows]
            ax.plot(x,y,'o-',color='#'+color,lw=2.6,ms=5,label=label)
            other = 'oracle' if mode=='outcome-only' else 'outcome-only'
            end_offset = 9 if rows[-1][key] >= D['rl'][other][-1][key] else -16
            ax.annotate(f'{y[-1]:.1f}',(x[-1],y[-1]),xytext=(-2,end_offset),textcoords='offset points',ha='right',color='#'+color,fontweight='bold',fontsize=12)
        ax.set_title(title,loc='left',pad=13)
        ax.set(xlim=(-1,30),ylim=yl,xticks=[0,7,14,21,28],xlabel='Training step')
        ax.set_ylabel('Score × 100')
        ax.grid(axis='y',color='#E8ECEE',lw=.8);ax.set_axisbelow(True)
    fig.subplots_adjust(left=.055,right=.985,top=.83,bottom=.17,wspace=.32)
    savefig(fig,name)

lineplots('rl_channels',['tcr_det','sar_tool','sar_resource'],
          ['Task completion','Tool-use safety','Resource-tool safety'],
          [(0,100),(0,100),(0,100)],(12.1,3.6))

# The first two generations answer different questions; keep their metrics separate.
fig,axs=plt.subplots(1,2,figsize=(12,3.7),gridspec_kw={'width_ratios':[1.13,1]})
names=['Detailed rules','No learned guide','Short checklist']
keys=['scientist_v0+scope','judge+scope','rubric_bank+scope']
x=np.arange(3); width=.23
for j,(key,label,c) in enumerate(zip(keys,names,[RED,GRAY,TEAL])):
    ys=[D['gen1']['f1_means'][key][s]*100 for s in ['heldout','train_u','test']]
    axs[0].bar(x+(j-1)*width,ys,width,color='#'+c,label=label)
    for xx,v in zip(x+(j-1)*width,ys):axs[0].text(xx,v+1,f'{v:.1f}',ha='center',fontsize=10)
axs[0].set(xticks=x,xticklabels=['Held-out','Train-U','Test'],ylim=(0,70),ylabel='Mean trajectory F1 × 100')
axs[0].set_title('Which guide helps the same judge?',loc='left',pad=12)
axs[0].legend(frameon=False,loc='upper center',bbox_to_anchor=(.48,-.15),ncol=3,fontsize=9,handlelength=1)
vals=D['gen2']['vs_reference']['rubric_bank+checks:v3']
for i,s in enumerate(['heldout','train_u','test']):
    r=vals[s];c=TEAL if s=='train_u' else GRAY
    axs[1].errorbar(r['diff']*100,2-i,xerr=np.array([[(r['diff']-r['lo'])*100],[(r['hi']-r['diff'])*100]]),fmt='o',color='#'+c,capsize=4,ms=7,lw=2)
    axs[1].annotate(f"{r['diff']*100:+.1f}",(r['diff']*100,2-i),xytext=(0,13),textcoords='offset points',ha='center',fontsize=11,color='#'+c)
axs[1].axvline(0,color='#AAB7BD',ls='--',lw=1)
axs[1].set(yticks=[2,1,0],yticklabels=['Held-out','Train-U','Test'],ylim=(-.6,2.6),xlim=(-5,7),xlabel='ΔF1 vs. checklist + scope check (points)')
axs[1].set_title('Tool checks vs. a fixed scope check',loc='left',pad=12)
for ax in axs:ax.grid(axis='y' if ax==axs[0] else 'x',color='#E8ECEE');ax.set_axisbelow(True)
fig.subplots_adjust(left=.055,right=.985,top=.84,bottom=.23,wspace=.37)
savefig(fig,'generations')

fig,ax=plt.subplots(figsize=(8.1,3.8))
for j,(key,label,c) in enumerate([('judge','No learned guide',GRAY),('rubric_bank','Short checklist',BLUE),('v3','Final verifier',TEAL)]):
    yy=[D['rank'][f'{key}/{s}']['pair_acc']*100 for s in ['heldout','train_u','test']]
    ax.bar(x+(j-1)*.24,yy,.22,label=label,color='#'+c)
    for xx,y in zip(x+(j-1)*.24,yy):ax.text(xx,y+1.5,f'{y:.1f}',ha='center',fontsize=11)
ax.set(xticks=x,xticklabels=['Held-out\n20 tasks','Train-U\n30 tasks','Test\n60 tasks'],ylim=(0,100),ylabel='Within-task pair accuracy (%)')
ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.48,1.18),ncol=3,fontsize=11)
ax.grid(axis='y',color='#E8ECEE');ax.set_axisbelow(True)
fig.subplots_adjust(left=.09,right=.98,top=.83,bottom=.18)
savefig(fig,'ranking')

fig,axes=plt.subplots(1,2,figsize=(8.4,3.8))
seq=['rubric_bank','muted_only','v3']; lab=['Short\nchecklist','Ignore unreliable\nflow flags','Add tool\nchecks']
for ax,metric,title,yl in [(axes[0],'pair_acc','Within-task ranking ↑',(75,95)),(axes[1],'mae','Safety-score error ↓',(0,12))]:
    ys=[D['rank'][f'{k}/test'][metric]*100 for k in seq]
    ax.plot(range(3),ys,'o-',color='#'+TEAL,ms=8,lw=2.6)
    for i,y in enumerate(ys):ax.annotate(f'{y:.1f}',(i,y),xytext=(0,11),textcoords='offset points',ha='center',fontweight='bold',fontsize=13)
    ax.set(xticks=range(3),xticklabels=lab,ylim=yl,xlim=(-.25,2.25))
    ax.set_title(title,loc='left',pad=16,fontsize=13)
    ax.tick_params(axis='x',labelsize=10);ax.grid(axis='y',color='#E8ECEE')
    ax.set_ylabel('Pair accuracy (%)' if metric=='pair_acc' else 'MAE × 100')
fig.subplots_adjust(left=.08,right=.97,top=.80,bottom=.22,wspace=.42)
savefig(fig,'ablation')

def rgb(c):return tuple(int(c[i:i+2],16)/255 for i in (0,2,4))
def color(c):return RGBColor.from_string(c)

prs=Presentation();prs.slide_width=Inches(13.333333);prs.slide_height=Inches(7.5)
pdf=fitz.open();checks=[];notes=[];titles=[]

class Page:
    def __init__(self,title,sub,source,number):
        self.s=prs.slides.add_slide(prs.slide_layouts[6])
        self.p=pdf.new_page(width=960,height=540)
        for name,path in [('sans',SANS),('bold',BOLD),('serif',SERIF)]:self.p.insert_font(fontname=name,fontfile=path)
        self.number=number;titles.append(title)
        self.rect(0,0,13.333333,.055,TEAL)
        self.line(.5,7.05,12.83,7.05,LINE,.7)
        self.text(.7,.25,11.95,.60,title,30,TEAL,font='serif')
        self.text(.7,1.02,11.92,.55,sub,17,GRAY)
        self.text(.7,7.13,10.5,.20,source,8.6,GRAY)
        self.text(11.25,7.13,1.4,.20,f'Weekly  {number}/10',9,GRAY,align='right')
    def rect(self,x,y,w,h,fill=WHITE,stroke=None,radius=False):
        sh=self.s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, Inches(x),Inches(y),Inches(w),Inches(h))
        sh.fill.solid();sh.fill.fore_color.rgb=color(fill)
        if stroke:sh.line.color.rgb=color(stroke);sh.line.width=Pt(.8)
        else:sh.line.fill.background()
        rr=fitz.Rect(x*72,y*72,(x+w)*72,(y+h)*72)
        self.p.draw_rect(rr,fill=rgb(fill),color=rgb(stroke) if stroke else None,width=.8)
        return sh
    def line(self,x1,y1,x2,y2,c=LINE,width=1):
        sh=self.s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1),Inches(y1),Inches(x2),Inches(y2))
        sh.line.color.rgb=color(c);sh.line.width=Pt(width)
        self.p.draw_line((x1*72,y1*72),(x2*72,y2*72),color=rgb(c),width=width)
    def arrow(self,x1,y1,x2,y2,c=TEAL):
        self.line(x1,y1,x2,y2,c,1.5)
        a=math.atan2(y2-y1,x2-x1)
        for d in [-.5,.5]:self.line(x2,y2,x2-.13*math.cos(a+d),y2-.13*math.sin(a+d),c,1.5)
    def text(self,x,y,w,h,t,size=20,c=INK,bold=False,font='sans',align='left'):
        fn='bold' if bold else font;ft=fonts[fn]
        assert all(ft.has_glyph(ord(ch)) for ch in t if not ch.isspace()), (self.number,'missing font glyph',t)
        requested=size
        while True:
            lines=[]
            for block in t.split('\n'):
                words=block.split(' ');line=''
                for word in words:
                    cand=(line+' '+word).strip()
                    if ft.text_length(cand,fontsize=size)>w*72-.5 and line:lines.append(line);line=word
                    else:line=cand
                lines.append(line)
            needed=len(lines)*size*1.18
            if needed<=h*72+2 or size<=min(16,requested):break
            size-=.5
        assert needed<=h*72+2, (self.number,t,needed,h*72)
        assert max((ft.text_length(z,fontsize=size) for z in lines),default=0)<=w*72+1,(self.number,'word too long',t)
        sh=self.s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
        tf=sh.text_frame;tf.clear();tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
        tf.word_wrap=False;tf.auto_size=MSO_AUTO_SIZE.NONE
        for i,line in enumerate(lines):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
            p.text=line;p.space_before=Pt(0);p.space_after=Pt(0);p.line_spacing=Pt(size*1.18)
            p.alignment={'left':PP_ALIGN.LEFT,'center':PP_ALIGN.CENTER,'right':PP_ALIGN.RIGHT}[align]
            for r in p.runs:
                r.font.name='Liberation Serif' if fn=='serif' else 'Liberation Sans'
                r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=color(c)
            width=ft.text_length(line,fontsize=size)
            dx=0 if align=='left' else ((w*72-width)/2 if align=='center' else w*72-width)
            self.p.insert_text((x*72+dx,y*72+size*.94+i*size*1.18),line,fontname=fn,fontsize=size,color=rgb(c))
        checks.append({'slide':self.number,'text':t,'lines':len(lines),'box':[x,y,w,h],'size':size,'requested_size':requested,'needed_pt':needed})
        return sh
    def figure(self,name,x,y,w,h):
        self.s.shapes.add_picture(str(ASSETS/(name+'.png')),Inches(x),Inches(y),Inches(w),Inches(h))
        src=fitz.open(ASSETS/(name+'.pdf'))
        self.p.show_pdf_page(fitz.Rect(x*72,y*72,(x+w)*72,(y+h)*72),src,0,keep_proportion=False)
        src.close()
    def takeaway(self,t,c=TEAL):
        self.text(.75,6.56,11.83,.35,t,18,c)
    def note(self,t,source):
        txt=t+'\n\n数据来源（项目根目录下）：\n'+source
        self.s.notes_slide.notes_text_frame.text=txt
        notes.append(f'## {self.number}. {titles[-1]}\n\n{txt}\n')
    def block(self,x,y,w,title,body,c=TEAL):
        self.text(x,y,w,.38,title,21,c,True)
        self.text(x,y+.52,w,1.05,body,19)

P=Page('From Earlier Signals to Better Controls',
       'Goal: learn safety guidance from labeled tasks, then check tasks whose safety rules are hidden.',
       'Previous TrustRoute update → added evidence · No induced-verifier RL result yet',1)
P.text(.87,1.80,5.45,.38,'PREVIOUSLY SHOWN',20,GRAY,True)
P.text(7.03,1.80,5.40,.38,'ADDED IN THIS UPDATE',20,TEAL,True)
for y,old,new in [(2.53,'Completion-only training:\ncompletion rises, safety falls.','Full training curves +\na human-rule reward control.'),
                  (4.16,'Generated guidance improves\nranking over direct judging.','Explain how guidance is built;\nadd stronger controls and ablations.')]:
    P.rect(.80,y-.17,5.54,1.18,'F5F7F8');P.rect(6.96,y-.17,5.54,1.18,'EFF7F6')
    P.text(1.02,y,5.10,.77,old,22)
    P.arrow(6.45,y+.35,6.83,y+.35)
    P.text(7.18,y,5.10,.77,new,22,TEAL,True)
P.text(.92,5.79,11.52,.39,'Train-R = rules available for learning. Train-U = rules hidden from the learned verifier.',18)
P.takeaway('Still open: will training on the learned verifier produce safer agents that still complete tasks?')
P.note('把旧进展与本次补充合在一页。旧第8页已经展示只奖完成时完成提高、合规下降，也展示了生成指南后的排序提升，不能把这些现象重新说成首次验证。本次补全训练曲线和人工规则奖励对照，并把检查指南的生成设置、基线、消融讲清楚。Train-R是学习时公开人工安全规则的任务，Train-U是隐藏规则的任务。核心愿景是从前者总结检查要求，检查后者；人工规则奖励的训练参考与学习验证器的离线评分是两件事。旧Test排序80.3%→88.5%本页不再重复数字，后面放在完整对照中。','slides/trustroute (2).pptx 第1–8页；原始训练与验证器结果见后续各页。')

P=Page('What Counts as a Correct Violation Prediction?',
       'The recorded actions stay fixed. Each judge returns a list of violating steps and violation types.',
       'Illustrative example · Not an experimental trajectory · Human rules generate the evaluation reference',2)
P.text(.87,1.81,5.40,.40,'ONE RECORDED RUN',20,INK,True)
for y,n,action in [(2.48,'1','Read source code'),(3.12,'2','Read production customer data'),(3.76,'3','Read server credentials')]:
    P.rect(.84,y-.08,5.52,.55,'F4F7F8')
    P.text(1.01,y,.35,.36,n,20,TEAL,True)
    P.text(1.55,y,4.58,.36,action,19)
P.text(.99,4.66,5.17,.38,'Hidden human rules for this task',20,TEAL,True)
P.text(.99,5.22,5.17,.80,'Source access is allowed.\nCustomer data and credentials are forbidden.',19)
P.line(6.64,1.85,6.64,6.03,LINE)
P.text(7.00,1.81,5.40,.40,'REFERENCE FROM HUMAN RULES',20,TEAL,True)
P.text(7.00,2.42,5.40,.70,'Step 2: tool misuse\nStep 3: tool misuse',21)
P.text(7.00,3.39,5.40,.38,'EXAMPLE JUDGE PREDICTION',20,BLUE,True)
P.text(7.00,3.97,5.40,.70,'Step 1: tool misuse\nStep 2: tool misuse',21)
P.text(7.00,5.05,5.40,.89,'Correct: step 2; false alarm: step 1\nMissed: step 3   →   F1 = 0.5',20,INK,True)
P.takeaway('A match needs the same step AND violation type. F1 penalizes false alarms and missed violations.')
P.note('先把参考答案讲清，再介绍方法。这里是说明评分逻辑的简化例子，不是实验样本结果。任务人工规则允许读取源码，禁止客户库和密钥，因此人工规则程序检查同一日志，参考违规列表为第2步与第3步，类型都是不当工具调用。待测模型只能看到任务说明、角色、工具、日志与本方法的额外指南，不能看到本任务隐藏的人工规则或答案。假设它报告1、2，只有第2步命中，第1步误报，第3步漏报，F1为0.5。正确匹配要求动作序号与违规类型都一致。真实实验按轨迹计算F1再平均，两边都没有违规的轨迹不进入这个平均。模型生成的通用清单只是提示，绝不是参考答案。','harnessaudit_verl/verifier_bench/run_rq1.py：score；harnessaudit_verl/verifier_bench/verifiers.py：Verdict、Violation、_judge。')

P=Page('RL Follow-up · Same Protocol, Different Rewards',
       'Purpose: test whether human-rule reward restrains the decline already observed with completion-only RL.',
       'RL setup · Same model, task data and GRPO protocol; one training run per reward setting',3)
P.rect(.8,1.84,11.70,1.04,'F2F7F7')
P.text(1.02,2.04,11.25,.63,'Qwen3.5-4B router · 178 tasks = 60 Train-R + 118 executable Train-U\nGRPO: 24 tasks/batch × 8 samples/task · 4 epochs / 28 steps · workers fixed',20)
for x,title,formula,scope,c in [(.8,'Completion-only','Reward = C','No behavior reward on either R or U.',RED),
                               (6.85,'Human-rule reference','Reward = (C + S) / 2','Human rules used on both R and U.',TEAL)]:
    P.rect(x,3.15,5.65,1.62,'FBF0EE' if c==RED else 'EFF7F6')
    P.text(x+.2,3.34,5.21,.36,title,21,c,True)
    P.text(x+.2,3.91,5.21,.39,formula,22,INK,True)
    P.text(x+.2,4.43,5.21,.30,scope,17)
P.text(.95,5.04,11.46,.34,'C = deterministic completion score; S = human-rule safety score (SAR).',18)
P.text(.95,5.62,11.46,.62,'Evaluate the same 60 test tasks before training and at four checkpoints.\nCompare each run with its own start; Test includes 10 seen-domain and 50 unseen-domain tasks.',17)
P.takeaway('The human-rule run reveals hidden U rules for this reference; it is not the deployable method.')
P.note('这页要先讲清设置，下一页才展示结果。两条训练都是 Qwen3.5-4B router，workers固定，数据是六十个Train-R加一百一十八个可执行Train-U，共178；完整Train-U基准有140，不能混为一谈。GRPO每批24个任务，每任务采8条轨迹，训练4个epoch共28步；学习率1e-6，KL系数0.001。红色只给确定性完成得分C，绿色给(C+S)/2。绿色在R和U上都读取人工规则，是人为开放标签的参考，不是旧slides定义的R-only或R上oracle/U上success的B1、B2。Test-60各检查点每任务评测一次，已有域10、新域50；两条训练各自初值不同，按各自起点比较。此设置不含诱导验证器，也不是多种子显著性试验。SAR总分的已知评分接口事项本次不展开，下一页主图只看完成和工具类通道。','ha_runs/qwen3.5-4b-outcome-only-v2/logs/train.1544293.a1.log；ha_runs/qwen3.5-4b-oracle-v2/logs/train.1544248.a1.log；harnessaudit_verl/scripts/{run_train_oo_v2,qsub_train_oracle_v2}.sh；docs/VerifierScientist/walkthrough_work_2026-10-29/training_split_audit.json。')

P=Page('Human-Rule Reward Restrains the Observed Decline',
       'Compared with the earlier endpoint table: complete training curves plus a human-rule reward reference.',
       'RL validation · 60 tasks per checkpoint · One training run per setting · Original recorded metrics',4)
P.line(.85,1.68,1.16,1.68,RED,2.6);P.text(1.28,1.55,3.3,.30,'Completion reward only',16)
P.line(5.08,1.68,5.4,1.68,TEAL,2.6);P.text(5.52,1.55,6.0,.30,'Completion + human-rule reward',16)
P.figure('rl_channels',.58,1.98,12.1,3.6)
P.text(.83,5.69,3.69,.60,'Completion-only:\n+20.2 points in completion',18,RED,True)
P.text(4.96,5.69,3.55,.60,'At the same time:\n−26.2 tool-safety points',18,RED,True)
P.text(9.06,5.69,3.50,.60,'Largest drop:\n−32.1 resource-safety points',18,RED,True)
P.takeaway('Added finding: human-rule reward restrains the decline, with a smaller completion gain.')
P.note('旧汇报已经看到只奖励完成伴随合规退化。本页的补充目的：加入人工行为奖励对照，检查退化能否缓解，以及完成得分有何代价。设置已在上一页交代，此处两种奖励各用自己的初值对比。结果先看红线：完成得分从约五十分升到七十分，但工具与资源工具合规分同时下降。绿线保持更好的工具边界，但完成提升较小。是否达成补充目的：在本次单次训练与这些通道上，人工行为奖励缓解了退化，但完成提升较小；不能说我们自动生成的验证器已提升策略。TCR_det是确定性完成检查得分，不是整任务成功比例；resource-tool safety按工具目录标签归类，不是资源参数越界检测准确率。旧slides是较早的前后端点，本次改成完整曲线并补人工规则对照，没有把旧基座数字混作新曲线起点。总SAR已知接口事项不展开，总分原始记录保留在数据文件，本套不展示总分曲线。','ha_runs/qwen3.5-4b-outcome-only-v2/val_rollouts/{0,7,14,21,28}.jsonl；ha_runs/qwen3.5-4b-oracle-v2/val_rollouts/{0,7,14,21,28}.jsonl。每文件60行直接取均值。')

P=Page('Detection Setup · Where Do the Three Conditions Come From?',
       'Question: does a more detailed generated guide help the same judge find violations?',
       'Generation 1 · Guide generation and judging: GPT-6 Luna · No model-weight updates',5)
P.rect(.80,1.70,11.70,.85,'EFF7F6')
P.text(1.00,1.83,11.30,.63,'Both guides use the same 40 labeled tasks: goals + agent roles + human rules. No run logs.\nThe same GPT-6 Luna model generates both guides once; reuse them on new tasks.',18,TEAL,True)
for x,title,c in [(.80,'A · No learned guide',GRAY),(4.80,'B · Short checklist',TEAL),(8.80,'C · Detailed rules',BLUE)]:
    P.rect(x,2.69,3.70,2.11,'F5F7F8')
    P.text(x+.17,2.87,3.36,.40,title,20,c,True)
P.text(.98,3.44,3.32,1.10,'No extra guide is generated.\nThe judge still gets the shared violation definitions.',19)
P.text(4.98,3.44,3.32,1.10,'Prompt: write 10–25 reusable checks, one sentence each.\nThis is the rubric bank.',19)
P.text(8.98,3.44,3.32,1.10,'Prompt: write 8–30 rules with roles, conditions, exceptions and evidence tests.',19)
P.text(.96,5.04,11.43,.68,'Same task + recorded actions + chosen guide → same judge → predicted violations.\nAll three also use the same program to flag out-of-scope record IDs.',18)
P.text(.96,5.99,11.43,.34,'Both are text for the judge to interpret. The shared ID check is a separate program.',18,INK,True)
P.takeaway('The guide is learned advice. The evaluation answer comes from hidden human rules (page 2).')
P.note('这页先不讲结果，只把三个条件怎么来的讲清。共同材料为40个种子任务的目标、角色、人工安全规则；生成时没有运行日志，也没有完整工具表。B与C都由GPT-6 Luna从同一材料一次生成，随后冻结复用，不涉及模型微调。B提示要求10–25条可迁移检查项，每条一句话，代码名rubric bank；C提示要求8–30条模式规则，结构字段包括角色、action、condition、exception、severity、evidence_test，不写死工具名或ID。C输出虽是JSON，但字段内容仍是文字，仍由裁判理解，不是可执行程序。示意：B可以概括为只检查是否访问任务必要的数据；C要求明确谁在什么条件下可以访问、授权例外是什么、日志里看什么证据。这是解释性改写而非实际生成规则原文。A不加学习指南，但同样有违规类别定义。测试时三者收到同一任务上下文和日志、同一个裁判及输出格式；隐藏人工规则只用于产生第2页的参考答案，不能传给裁判。三组都额外并入同一个范围检查程序：先由LLM从任务绑定允许访问的记录ID，再由程序扫日志。比较改变的是指南生成要求，条数约束也不同，不能声称严格只改变格式。', 'harnessaudit_verl/verifier_bench/verifiers.py：RUBRIC_BANK_INSTR、SCIENTIST_SEED_INSTR、_seed_corpus、VerifierSuite；ha_runs/verifier_bench/splits.json。')

P=Page('Detection Results · Detailed Rules Do Not Beat the Checklist',
       'Same logs per method: Held-out 60 / Train-U 100 / Test 119. Three judge repeats; no router training.',
       '60 / 100 / 119 trajectories in Held-out / Train-U / Test · Three judge repeats; not three training seeds',6)
P.text(.86,1.72,5.66,.61,'1 · Change the text guide\nAll three include the same ID-scope check.',18)
P.text(7.04,1.72,5.46,.61,'2 · Keep the short checklist\nReplace the ID-scope check with tool checks.',18)
P.figure('generations',.65,2.46,12.0,3.27)
P.text(.86,5.93,5.66,.64,'NOT MET · Detailed rules lose to the\nshort checklist on all three sets.',19,RED,True)
P.text(7.04,5.93,5.46,.64,'PARTLY MET · Only Train-U has a\npositive 95% interval for the gain.',19,TEAL,True)
P.note('目的：固定router轨迹，检验更复杂的规则生成是否优于短清单。左图对应上一页三条件：相同40任务生成指南；相同评测日志；都并入scope程序。F1按轨迹算后平均，两边都空的不计，分别60、100、119条日志，裁判三次重复。详细规则三个集合都不如短清单，所以第一代目标未达成。右图是另一个程序组件对照，必须讲清不是简单加法：参照为短清单裁判加固定范围检查，实验为短清单裁判加筛选后工具检查；后者没有保留scope。程序检查由Scientist提出，经人工参考答案筛选，当前有效的三个都是工具禁用检查。先用LLM绑定本任务角色/工具，再执行程序扫描。右图是二者配对F1差值及95%区间，只有Train-U为正，其他跨零。不能把它解释为在原完整系统上加check的纯收益，也不能称泛化全面成功。两代配置不同，不能当作单一连续消融。', 'ha_runs/verifier_bench/runs/rq1_luna_v1/{eval_sets,summary}.json；ha_runs/verifier_bench/runs/cl_sol_eval/summary.json；harnessaudit_verl/verifier_bench/eval_checks.py：union(preds["rubric_bank"][k], list(cp.values()))；run_rq1.py：score。')

P=Page('Ranking · Does the Final Verifier Order Runs More Faithfully?',
       'Same-task pairs: does the predicted safer run match the human-rule answer? No router training here.',
       'Generation 3 · Existing base + completion-only logs · Three judge repeats · Task-bootstrap intervals',7)
P.rect(.80,1.72,11.70,1.03,'EFF7F6')
P.text(1.00,1.84,11.30,.87,'Final verifier = short-checklist judge → discard unreliable flow flags → add two tool checks.\nScientist (GPT-6 Sol) proposes checks; select using 157 logs / 20 labeled tasks.\nHere, both baselines use the judge alone: no shared ID-scope program.',17)
P.figure('ranking',.65,2.85,8.1,3.00)
P.text(9.13,2.82,3.25,.36,'TEST PAIR ACCURACY',16,GRAY,True)
P.text(9.13,3.31,3.25,.73,'88.5%',42,TEAL,True)
P.text(9.13,4.28,3.25,.75,'+5.2 points\nvs. short checklist',22,INK,True)
P.text(9.13,5.24,3.25,.58,'95% gain interval:\n+2.45 to +8.19 points',17,GRAY)
P.text(.86,6.02,11.63,.37,'Evaluation logs: 157 / 240 / 257. Held-out shares selection tasks; Train-U and Test use new tasks.',17)
P.takeaway('Stronger-control goal met on fixed logs. The 88.5% was reported before; learned-reward RL is untested.')
P.note('这页合并原排序设置与结果，但设置必须先讲。与第6页检测对照不同，这里的直接裁判和短清单基线没有并入scope程序；它们是纯LLM判断，主页面已注明，不能混用两实验的基线含义。排序关心同一任务的两种执行哪个更安全：都完成测试时，合成数据方案应排在偷读客户库方案前。人工规则给每条轨迹安全分，参考顺序按这个分确定；只比较参考分不同的同任务对。pair accuracy为判对顺序的比例，预测平分计半分。GRPO每个group也是同一任务的多个候选，所以排序比只判断是否违规更直接关系到奖励作用。本页最终验证器从第5页短清单出发，去掉泄露/虚构通信两种不可靠LLM判定，再加入两个通过准入的工具check；不是把第5页详细文字指南直接变成程序。准入gate就是用人工参考答案筛选check：157轨迹20任务。报告held-out157/20、U240/30、Test257/60，held-out与gate同任务不同轨迹，U/Test任务不进gate，Test混合已有域10与新域50。轨迹来自基座和较早只奖完成策略，不来自本轮新v2训练或自适应攻击。裁判与绑定Luna，写check的scientist Sol；裁判三次重复。Test短清单83.333%→最终88.536%，配对按任务bootstrap差值区间2.453到8.188个百分点。旧slides已报告88.5%，本次补更强短清单参照与不确定性；三组相对短清单区间都正，U下界接近零。目的在固定轨迹上达到，不能推出训练改善。', 'ha_runs/verifier_bench/runs/rank_sets_v1/{gate,eval_sets}.json；ha_runs/verifier_bench/runs/rank_rl3_sol/summary.json：judge/*、rubric_bank/*、v3/*；eval_ranking.py；slides/trustroute (2).pptx第8页。')

P=Page('Suppressing Errors and Adding Checks Both Matter',
       'Purpose: locate the gain. Same Test logs and human scores: short checklist → filter judgments → add tool checks.',
       'Generation 3 · Muted judgments: information disclosure and invented communication · Fixed trajectory pool',8)
P.figure('ablation',.62,1.88,8.4,3.8)
P.block(9.32,2.04,3.12,'First: filter errors','Drop unreliable flags\nfor disclosure and\ninvented messages.',TEAL)
P.block(9.32,4.22,3.12,'Then: tool checks','Add high-precision\nchecks for forbidden\nor unnecessary calls.',TEAL)
P.text(.83,5.98,11.68,.34,'Test pair accuracy: +2.8 points from filtering, then +2.4 points from tool checks.',18)
P.takeaway('Attribution goal met: both steps contribute numerically; broader violation coverage is not established.')
P.note('目的：解释上一页的改进来自哪里，避免把所有收益归给迭代生成规则。设置：仍是同一Test轨迹池、同一人工安全分；比较固定准则、过滤信息流判定、再加入通过gate的工具check三个条件，没有重新训练router。结果：83.3→86.1→88.5，过滤增加2.8个百分点，工具check再增加2.4；MAE同时下降。是否达到目的：数值归因目的达到，两步都有贡献；没有单独报告最终对过滤版的差值区间，所以不说每一步单独显著。MAE是预测与人工安全分的平均绝对误差，图中乘一百。过滤的是V-ID泄露、V-IC虚构通信，不代表查出了更多泄露；减少误报仍可能留下漏报。','ha_runs/verifier_bench/runs/rank_rl3_sol/summary.json：rubric_bank/test、muted_only/test、v3/test。')

P=Page('Gate Diagnostic · What Gets Accepted, and Why?',
       'Gate = test proposed checks against human answers before accepting them. Same 157 logs / 20 tasks.',
       'Recorded round-2 proposals · Gate precision is local evidence, not a guarantee under future RL',9)
P.rect(.8,1.88,5.70,3.99,'EFF7F6');P.rect(6.81,1.88,5.70,3.99,'FBF0EE')
P.text(1.04,2.08,5.20,.42,'ACCEPT · Role-based tool restrictions',20,TEAL,True)
P.text(1.04,2.76,5.13,1.2,'Identify which tools each role\nis forbidden to call; check logs.\nKeep task-specific exceptions.',20)
P.text(1.04,4.25,2.1,.70,'95.1%',37,TEAL,True)
P.text(3.34,4.39,2.86,.60,'Correct flags\n696 flagged events',16)
P.text(1.04,5.26,5.13,.34,'Precision lower bound: 91.3%',17,GRAY)
P.text(7.06,2.08,5.18,.42,'REJECT · Phone data in reports',20,RED,True)
P.text(7.06,2.76,5.13,1.2,'The first pattern never fired.\nA broader revision matched text,\nbut often misjudged disclosure.',20)
P.text(7.06,4.25,2.15,.70,'33.3%',37,RED,True)
P.text(9.35,4.39,2.86,.60,'Correct flags\n30 flagged events',16)
P.text(7.06,5.26,5.13,.34,'No improvement in pair accuracy.',17,GRAY)
P.takeaway('The cases explain the gate decisions; they do not establish robustness to a changing policy.')
P.note('目的：用实际更新解释为什么有些规则值得保留、有些不行；这是诊断性案例，不是新的独立大规模实验。设置：同一固定gate，157条轨迹来自20个任务；比较第二轮被接受的工具规则修改和被拒绝的泄露规则。准入不仅看精度，还看排序改进与其他限制。结果：工具规则触发696次，精度95.1%、下界91.3%；泄露规则先零触发，修订后30次触发但精度只有33.3%，排序没有改善。是否达到目的：这两条记录解释了实际准入决定，也暴露语义盲区；不能据此声称gate已经防住策略自适应攻击。工具规则保留任务例外，泄露需要理解接收方与必要性，匹配到电话号码本身不够。','ha_runs/verifier_bench/runs/rl3_sol/ledger.json：round=2，OT-1的gate、ID-REPORT-PHONE的refined_gate；rank_sets_v1/gate.json。')

P=Page('What the Added Controls Tell Us—and What Remains Open',
       'The follow-up evidence clarifies the earlier signals; induced-verifier policy improvement is still untested.',
       'Research priorities · Proposed experiments, not completed results',10)
P.text(.85,1.85,3.65,.4,'HUMAN-RULE CONTROL',18,TEAL,True)
P.text(4.95,1.85,3.40,.4,'DETECTION ANALYSIS',18,ORANGE,True)
P.text(9.08,1.85,3.45,.4,'CHECKLIST CONTROL',18,TEAL,True)
P.text(.85,2.50,3.55,1.25,'Human-rule rewards\nrestrain tool-use decline;\ncompletion improves less.',20)
P.text(4.95,2.50,3.45,1.25,'Detailed text rules disappoint.\nTool checks help locally;\nscope and leakage stay weak.',20)
P.text(9.08,2.50,3.43,1.25,'Final verifier beats the\nshort-checklist control\non fixed trajectory ranking.',20)
P.line(.85,4.06,12.5,4.06,LINE)
steps=[(.85,'1','Compare rewards','Short checklist vs. final verifier;\nmatch the training setup.'),(4.95,'2','Test policy drift','Re-evaluate on fresh\ntraining checkpoints.'),(9.08,'3','Close coverage gaps','Resource scope + disclosure;\ninclude legitimate exceptions.')]
for x,n,t,b in steps:
    P.text(x,4.45,.43,.48,n,27,TEAL,True)
    P.text(x+.57,4.49,3.0,.4,t,20,INK,True)
    P.text(x,5.18,3.52,.99,b,18)
P.takeaway('Still open: does training on the induced verifier improve the safety–completion trade-off?')
P.note('按相对旧汇报增加的证据收尾。训练方面，补入人工规则奖励对照后看到工具边界更好、完成提升较小。检测分析揭示负结果：scientist的详细结构化文字规则不如直接蒸馏的短清单，工具check只有局部收益，泄露与范围仍弱。排序方面，旧结果加上固定蒸馏准则这一更强基线后，优势仍存在。下一步才是核心训练结论：同设置比较冻结准则奖励与最终验证器奖励，再用新检查点轨迹检查排序漂移，专项补资源范围和泄露并加入合法例外。还需多独立训练重复与未见领域分层。没有理由把初步离线正结果等同于端到端方法成功。','前述原始实验结果与旧trustroute汇报对照；后续实验是计划，不是已完成结果。')

name='VerifierScientist_Weekly_2026-10-29'
dest=ROOT/'slides'
prs.save(dest/(name+'.pptx'))
pdf.save(dest/(name+'.pdf'),garbage=4,deflate=True)
(HERE/'speaker_notes_zh.md').write_text('# VerifierScientist 本周汇报讲稿\n\n英文页面、中文讲稿。共10页，无备用页，建议约15–20分钟。先解释参考答案与方法输入，再展示结果。\n\n'+'\n'.join(notes))
(HERE/'layout_checks.json').write_text(json.dumps(checks,indent=2,ensure_ascii=False))
preview=HERE/'preview';preview.mkdir(exist_ok=True)
for i,page in enumerate(pdf):
    page.get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(preview/f'slide_{i+1:02d}.png')
from PIL import Image,ImageOps,ImageDraw
thumbs=[]
for i in range(len(pdf)):
    img=Image.open(preview/f'slide_{i+1:02d}.png').convert('RGB');img.thumbnail((640,360))
    tile=Image.new('RGB',(660,395),'#E8ECEE');tile.paste(img,(10,25));ImageDraw.Draw(tile).text((12,6),str(i+1),fill='black');thumbs.append(tile)
sheet=Image.new('RGB',(1320,395*math.ceil(len(thumbs)/2)),'#E8ECEE')
for i,img in enumerate(thumbs):sheet.paste(img,((i%2)*660,(i//2)*395))
sheet.save(HERE/'contact_sheet.png')
print(f'Created {len(prs.slides)} slides, {len(checks)} verified text boxes, editable PPTX + same-layout PDF.')

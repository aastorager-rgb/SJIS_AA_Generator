"""0.1.7.5 workflow rebuilt with a single editable parameter registry."""
import sys,json,time,argparse,copy
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from PyQt5.QtCore import Qt,QThread,pyqtSignal,QTimer
from PyQt5.QtGui import QImage,QPixmap,QFont,QFontDatabase
from PyQt5.QtWidgets import *
from settings import ROOT,GROUPS,REGISTRY,PRESETS,default_parameters,normalize_params,preset_parameters
from sjis_refined_pipeline import SJISPipeline,read_rgb,validate_text

def pixmap(a):
    a=np.ascontiguousarray(a,dtype=np.uint8)
    if a.ndim==2:a=cv2.cvtColor(a,cv2.COLOR_GRAY2RGB)
    h,w,_=a.shape
    return QPixmap.fromImage(QImage(a.data,w,h,w*3,QImage.Format_RGB888).copy())
def layer_image(name,a):
    if name=='tone':return np.uint8(np.clip((1-a)*255,0,255))
    if a.dtype==bool:return np.uint8(~a)*255
    return 255-np.uint8(a)
def execute(pipeline,rgb,mask,values,progress=lambda _:None,log=lambda _:None,cancel=lambda:False,detail_mask=None,preview=lambda *_:None,stage=lambda _:None,preprocess_only=False):
    from work_progress import WorkProgress
    work=WorkProgress(stage);pipeline._work=work
    pipeline._detail_mask=None if detail_mask is None else detail_mask.copy()
    p=normalize_params(values);pipeline.configure(p);start=time.perf_counter()
    work.begin('선화 추출');log('1/3 선화 추출');b=pipeline.extract_lines(rgb,p['text_lines'],p['line_method'],p['threshold'],p['thickness'],p['kmeans_k'],True)
    if cancel():raise InterruptedError()
    preview('line',(255-b).copy());work.begin('세선화');log('2/3 세선화');thin=pipeline.process_thinning(b,p['clean'],p['thin_method'])
    if cancel():raise InterruptedError()
    preview('thin',(255-thin).copy())
    if preprocess_only:
        work.finish();return dict(kind='preprocess',line=255-b,thin=255-thin,metadata=dict(parameters=p,seconds=time.perf_counter()-start,stages=work.timings))
    log('3/3 문자 매칭');text,grid,aa=pipeline.generate(rgb,thin,mask,p,progress,log,cancel)
    if text is None or cancel():raise InterruptedError()
    work.finish();pipeline.last_metadata['stages']=work.timings
    return dict(text=text,aa=aa,before_templates=pipeline.last_before_templates.copy(),grid=grid,line=255-b,thin=255-thin,target=255-pipeline.last_target,layers={k:layer_image(k,a) for k,a in pipeline.last_layers.items()},
                metadata=dict(pipeline.last_metadata,seconds=time.perf_counter()-start),mask=None if mask is None else mask.copy(),detail_mask=None if detail_mask is None else detail_mask.copy())
def save_result(result,outdir,stem):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True);text=result['text'];validate_text(text)
    (outdir/(stem+'.txt')).write_text(text,encoding='cp932');(outdir/(stem+'.utf8.txt')).write_text(text,encoding='utf-8')
    for name,a in dict(aa=result['aa'],before_templates=result['before_templates'],line=result['line'],thin=result['thin'],target=result['target'],grid=result['grid'],**result['layers']).items():
        Image.fromarray(a).save(outdir/(stem+('' if name=='aa' else '.'+name)+'.png'))
    (outdir/(stem+'.json')).write_text(json.dumps(result['metadata'],ensure_ascii=False,indent=2),encoding='utf-8')
    if result['mask'] is not None:Image.fromarray(result['mask']).save(outdir/(stem+'.painted_mask.png'))
    if result.get('detail_mask') is not None:Image.fromarray(result['detail_mask']).save(outdir/(stem+'.detail_mask.png'))
def generate_file(pipeline,path,outdir,params,mask=None,detail_mask=None):
    result=execute(pipeline,read_rgb(path),mask,params,detail_mask=detail_mask);result['metadata']['source']=str(path);save_result(result,outdir,Path(path).stem)
    return result['text'],result['aa'],result['metadata']

class ImagePane(QLabel):
    def __init__(self,parent=None):
        super().__init__(parent);self.full=None;self.setAlignment(Qt.AlignCenter);self.setMinimumSize(160,160)
        self.setStyleSheet('QLabel {background:#fafafa;border:1px solid #d0d5dc;}')
    def show_array(self,a):self.full=pixmap(a);self.refresh()
    def refresh(self):
        if self.full is not None:self.setPixmap(self.full.scaled(self.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))
    def resizeEvent(self,event):self.refresh();super().resizeEvent(event)
    def mouseDoubleClickEvent(self,event):
        if self.full is None:return
        d=QDialog(self);d.setWindowTitle('원래 크기로 보기');lay=QVBoxLayout(d);scroll=QScrollArea();label=QLabel();label.setPixmap(self.full);scroll.setWidget(label);lay.addWidget(scroll);d.resize(1000,780);d.exec_()

class PaintPane(ImagePane):
    def __init__(self,parent=None):
        super().__init__(parent);self.rgb=None;self.mask=None;self.detail_mask=None;self.detail_layer=False;self.value=255;self.brush=12;self.painting=False;self.undo_stack=[];self.enabled=True
    def set_source(self,rgb):self.rgb=rgb.copy();self.mask=np.zeros(rgb.shape[:2],np.uint8);self.detail_mask=np.zeros(rgb.shape[:2],np.uint8);self.undo_stack=[];self.update_mask()
    def update_mask(self):
        if self.rgb is None:return
        a=self.rgb.copy()
        if self.enabled:
            for value,color in [(255,[255,40,40]),(192,[175,60,230]),(128,[30,130,255]),(160,[255,106,20]),(96,[0,210,200]),(64,[255,185,20])]:
                pos=self.mask==value;a[pos]=np.uint8(.6*a[pos]+.4*np.array(color))
        if self.detail_layer:
            a=self.rgb.copy()
            for value,color in [(255,[30,220,100]),(128,[125,125,125])]:
                pos=self.detail_mask==value;a[pos]=np.uint8(.6*a[pos]+.4*np.array(color))
        self.show_array(a)
    def draw(self,pos):
        if self.rgb is None or not self.enabled:return
        h,w=self.mask.shape;scale=min(self.width()/w,self.height()/h);x=(pos.x()-(self.width()-w*scale)/2)/scale;y=(pos.y()-(self.height()-h*scale)/2)/scale
        if 0<=x<w and 0<=y<h:cv2.circle(self.detail_mask if self.detail_layer else self.mask,(round(x),round(y)),max(1,round(self.brush/scale)),self.value,-1);self.update_mask()
    def mousePressEvent(self,event):
        if event.button()==Qt.LeftButton and self.mask is not None and self.enabled:
            self.undo_stack.append((self.mask.copy(),self.detail_mask.copy()));self.undo_stack=self.undo_stack[-20:];self.painting=True;self.draw(event.pos())
    def mouseMoveEvent(self,event):
        if self.painting:self.draw(event.pos())
    def mouseReleaseEvent(self,event):self.painting=False
    def undo(self):
        if self.undo_stack:self.mask,self.detail_mask=self.undo_stack.pop();self.update_mask()
    def clear(self):
        if self.mask is not None:self.undo_stack.append((self.mask.copy(),self.detail_mask.copy()));(self.detail_mask if self.detail_layer else self.mask)[:]=0;self.update_mask()

class Job(QThread):
    progress=pyqtSignal(int);log=pyqtSignal(str);done=pyqtSignal(object);failed=pyqtSignal(str)
    preview=pyqtSignal(str,object);stage=pyqtSignal(object)
    def __init__(self,rgb,mask,params,parent=None,detail_mask=None):
        super().__init__(parent);self.rgb=rgb.copy();self.mask=None if mask is None else mask.copy();self.params=copy.deepcopy(params);self.cancelled=False;self.detail_mask=None if detail_mask is None else detail_mask.copy()
    def run(self):
        try:self.done.emit(execute(SJISPipeline(),self.rgb,self.mask,self.params,self.progress.emit,self.log.emit,lambda:self.cancelled,detail_mask=self.detail_mask,preview=self.preview.emit,stage=self.stage.emit))
        except InterruptedError:self.log.emit('생성을 취소했습니다.')
        except Exception as e:self.failed.emit(str(e))
    def cancel(self):self.cancelled=True

class SweepJob(QThread):
    cell=pyqtSignal(int,int,object);failed=pyqtSignal(str)
    def __init__(self,rgb,mask,cases,parent=None,detail_mask=None,preprocess_only=False):
        super().__init__(parent);self.rgb=rgb.copy();self.mask=None if mask is None else mask.copy();self.cases=copy.deepcopy(cases);self.cancelled=False;self.detail_mask=None if detail_mask is None else detail_mask.copy();self.preprocess_only=preprocess_only
    def run(self):
        pipe=SJISPipeline()
        try:
            for row,col,params in self.cases:
                if self.cancelled:break
                result=execute(pipe,self.rgb,self.mask,params,cancel=lambda:self.cancelled,detail_mask=self.detail_mask,preprocess_only=self.preprocess_only);self.cell.emit(row,col,result)
        except InterruptedError:pass
        except Exception as e:self.failed.emit(str(e))

class CompareWorker(QThread):
    completed=pyqtSignal(object,object);failed=pyqtSignal(str)
    def __init__(self,rgb,lines,size,parent=None):super().__init__(parent);self.rgb=rgb.copy();self.lines=lines;self.size=size
    def run(self):
        try:
            from preprocess_compare import compare
            im,settings=compare(self.rgb,self.lines,self.size);self.completed.emit(im,settings)
        except Exception as e:self.failed.emit(str(e))

class SweepDialog(QDialog):
    def __init__(self,parent,preprocess_only=False):
        super().__init__(parent);self.owner=parent;self.setWindowTitle('같은 설정으로 파라미터 비교');self.resize(1100,850);lay=QVBoxLayout(self)
        self.preprocess_only=preprocess_only
        if preprocess_only:self.setWindowTitle('선화·세선화까지만 비교 — 문자 매칭 생략')
        self.numeric=['line_method','thin_method','threshold','thickness','clean','kmeans_k','text_lines','font_size'] if preprocess_only else [k for k,r in REGISTRY.items() if isinstance(r[3],tuple)];self.x=QComboBox();self.y=QComboBox();self.y.addItem('없음',None)
        for k in self.numeric:self.x.addItem(REGISTRY[k][1],k);self.y.addItem(REGISTRY[k][1],k)
        self.x.setCurrentIndex(self.numeric.index('threshold' if preprocess_only else 'y_tolerance'));self.xvalues=QLineEdit('90, 115, 140' if preprocess_only else '0, 1, 2');self.yvalues=QLineEdit('0, 0.3, 0.6' if preprocess_only else '0.4, 0.8')
        form=QFormLayout();form.addRow('가로축',self.x);form.addRow('값 (쉼표 구분)',self.xvalues);form.addRow('세로축',self.y);form.addRow('값 (쉼표 구분)',self.yvalues);lay.addLayout(form)
        row=QHBoxLayout();self.runbutton=QPushButton('비교 시작');self.runbutton.clicked.connect(self.start);row.addWidget(self.runbutton)
        stop=QPushButton('중지');stop.clicked.connect(self.stop);row.addWidget(stop);lay.addLayout(row)
        self.table=QTableWidget();self.table.setIconSize(__import__('PyQt5.QtCore',fromlist=['QSize']).QSize(250,260));lay.addWidget(self.table)
        self.note=QLabel('결과를 더블 클릭하면 해당 셀의 설정과 AA를 본 화면에 적용합니다.');lay.addWidget(self.note);self.table.cellDoubleClicked.connect(self.apply_cell);self.results={};self.worker=None
        if preprocess_only:self.note.setText('선화·세선화만 계산합니다. 방식은 정확한 이름을 쉼표로 구분하세요. 더블 클릭하면 설정과 중간 이미지를 적용합니다.')
        if preprocess_only:
            def suggest(axis,field):
                key=axis.currentData()
                if key is None:return
                spec=REGISTRY[key][3]
                if isinstance(spec,list):
                    defaults={'line_method':['Ink Centerline','Soft AA Centerline','Semantic Photo 1'],'thin_method':['Zhang-Suen','Guo-hall','K3M']}
                    field.setText(', '.join(str(v) for v in defaults.get(key,spec) if v in spec));field.setToolTip('선택 가능한 값: '+', '.join(map(str,spec)))
                else:field.setText(str(REGISTRY[key][2]));field.setToolTip(REGISTRY[key][4])
            self.x.currentIndexChanged.connect(lambda:suggest(self.x,self.xvalues));self.y.currentIndexChanged.connect(lambda:suggest(self.y,self.yvalues))
        self.display=QComboBox();self.display.addItems(['세선화','선화','나란히']);self.display.setVisible(preprocess_only);lay.addWidget(self.display);self.display.currentIndexChanged.connect(self.redraw)
        save=QPushButton('비교 이미지 저장');save.clicked.connect(self.save_images);lay.addWidget(save)
    def start(self):
        try:
            base=self.owner.parameters();xkey=self.x.currentData();ykey=self.y.currentData()
            if xkey==ykey:raise ValueError('가로축과 세로축에 같은 설정을 지정할 수 없습니다.')
            def values(key,widget):
                if key is None:return [None]
                cast=str if isinstance(REGISTRY[key][3],list) and key not in ['font_size'] else int if isinstance(REGISTRY[key][2],int) else float
                return [cast(s.strip()) for s in widget.text().split(',') if s.strip()]
            xs=values(xkey,self.xvalues);ys=values(ykey,self.yvalues)
            if not xs or not ys or len(xs)*len(ys)>16:raise ValueError('한 번에 1~16개의 결과를 비교할 수 있습니다.')
            cases=[]
            for r,y in enumerate(ys):
                for c,x in enumerate(xs):
                    p=dict(base);p[xkey]=x
                    if ykey:p[ykey]=y
                    cases.append((r,c,normalize_params(p)))
            self.results={};self.table.clear();self.table.setRowCount(len(ys));self.table.setColumnCount(len(xs));self.table.setHorizontalHeaderLabels([str(x) for x in xs]);self.table.setVerticalHeaderLabels([str(y) if y is not None else '' for y in ys])
            for r in range(len(ys)):self.table.setRowHeight(r,280)
            for c in range(len(xs)):self.table.setColumnWidth(c,275)
            self.worker=SweepJob(self.owner.rgb,self.owner.source.mask,cases,self,detail_mask=self.owner.source.detail_mask,preprocess_only=self.preprocess_only);self.worker.cell.connect(self.receive);self.worker.failed.connect(lambda s:self.note.setText(s));self.worker.finished.connect(lambda:self.runbutton.setEnabled(True));self.runbutton.setEnabled(False);self.worker.start()
        except Exception as e:self.note.setText(str(e))
    def receive(self,r,c,result):
        self.results[r,c]=result;item=QTableWidgetItem();item.setToolTip(f"계산 시간 {result['metadata']['seconds']:.2f}초 · 더블 클릭하여 적용")
        a=result['aa'] if not self.preprocess_only else result['thin'] if self.display.currentIndex()==0 else result['line'] if self.display.currentIndex()==1 else np.concatenate([result['line'],result['thin']],axis=1)
        item.setIcon(__import__('PyQt5.QtGui',fromlist=['QIcon']).QIcon(pixmap(a)));self.table.setItem(r,c,item)
    def redraw(self):
        for (r,c),result in list(self.results.items()):self.receive(r,c,result)
    def save_images(self):
        directory=QFileDialog.getExistingDirectory(self,'비교 이미지 저장',str(ROOT))
        if directory:
            for (r,c),result in self.results.items():
                if self.preprocess_only:
                    for key in ['line','thin']:Image.fromarray(result[key]).save(Path(directory)/f'{r}_{c}.{key}.png')
                    (Path(directory)/f'{r}_{c}.json').write_text(json.dumps(result['metadata'],ensure_ascii=False,indent=2),encoding='utf-8')
                else:save_result(result,directory,f'{r}_{c}')
    def apply_cell(self,r,c):
        if (r,c) in self.results:
            result=self.results[r,c];self.owner.set_parameters(result['metadata']['parameters'])
            if self.preprocess_only:
                self.owner.result=None
                self.owner.text.clear()
                for key,pane in self.owner.panes.items():
                    if key not in ['line','thin']:pane.full=None;pane.clear()
                for key in ['line','thin']:self.owner.accept_preview(key,result[key])
            else:self.owner.accept_result(result)
            self.accept()
    def stop(self):
        if self.worker:self.worker.cancelled=True
    def done(self,r):
        self.stop()
        if self.worker and self.worker.isRunning():self.worker.wait()
        super().done(r)

class SJISApp(QMainWindow):
    def __init__(self):
        super().__init__();self.setWindowTitle('SJIS AA Generator 0.2.8');self.resize(1480,950);self.rgb=None;self.path=None;self.result=None;self.job=None;self.widgets={};self.rows={};self.labels={}
        central=QWidget();self.setCentralWidget(central);outer=QVBoxLayout(central);toolbar=QHBoxLayout();outer.addLayout(toolbar)
        self.toolbar_buttons=[]
        for label,callback in [('이미지 열기',self.load_image),('설정 불러오기',self.load_settings),('설정 저장',self.save_settings)]:
            button=QPushButton(label);button.clicked.connect(callback);toolbar.addWidget(button);self.toolbar_buttons.append(button)
        toolbar.addStretch();self.preset=QComboBox();self.preset.addItems(PRESETS);toolbar.addWidget(self.preset);apply=QPushButton('유형 기본값 적용');apply.clicked.connect(lambda:self.set_parameters(preset_parameters(self.preset.currentText())));toolbar.addWidget(apply)
        self.toolbar_buttons.append(apply)
        main=QSplitter();outer.addWidget(main,1);left=QWidget();ll=QVBoxLayout(left);left.setMinimumWidth(360);left.setMaximumWidth(480);self.toolbox=QToolBox();ll.addWidget(self.toolbox,1)
        for group,settings in GROUPS.items():
            panel=QWidget();form=QFormLayout(panel)
            for k,label,default,spec,tip in settings:
                container=QWidget();row=QHBoxLayout(container);row.setContentsMargins(0,0,0,0)
                if isinstance(default,bool):widget=QCheckBox();widget.toggled.connect(self.sync_enabled)
                elif isinstance(spec,tuple):
                    widget=QSpinBox() if isinstance(default,int) else QDoubleSpinBox();widget.setRange(spec[0],spec[1]);widget.setSingleStep(spec[2])
                    if isinstance(widget,QDoubleSpinBox):widget.setDecimals(2)
                    widget.valueChanged.connect(self.sync_enabled)
                elif isinstance(spec,list):
                    widget=QComboBox()
                    for value in spec:widget.addItem(str(value),value)
                    widget.currentIndexChanged.connect(self.sync_enabled)
                else:widget=QLineEdit()
                row.addWidget(widget);widget.setToolTip(tip);widget.setObjectName('param_'+k)
                if spec=='file':
                    button=QPushButton('…');button.setMaximumWidth(28);button.clicked.connect(lambda _,key=k:self.choose_file(key));row.addWidget(button)
                self.widgets[k]=widget;self.rows[k]=container;self.labels[k]=QLabel(label);form.addRow(self.labels[k],container)
            if group=='눈·입 템플릿':
                note=QLabel('한 눈씩 빨강, 입은 보라로 칠하세요.\n맞는 템플릿이 없으면 기존 결과를 유지합니다.');note.setWordWrap(True);form.addRow(note)
            scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(panel);self.toolbox.addItem(scroll,group)
        self.generate_button=QPushButton('AA 생성');self.generate_button.clicked.connect(self.generate);ll.addWidget(self.generate_button)
        row=QHBoxLayout();stop=QPushButton('중지');stop.clicked.connect(lambda:self.job.cancel() if self.job else None);row.addWidget(stop);sweep=QPushButton('파라미터 비교');sweep.clicked.connect(self.sweep);row.addWidget(sweep);ll.addLayout(row)
        self.preprocess_compare_button=QPushButton('선화·세선화 파라미터 비교');self.preprocess_compare_button.clicked.connect(self.sweep_preprocess);ll.addWidget(self.preprocess_compare_button)
        compare=QPushButton('선화 9종 비교');compare.clicked.connect(self.compare_lines);ll.addWidget(compare);save=QPushButton('AA·이미지·설정 저장');save.clicked.connect(self.save_output);ll.addWidget(save)
        self.progress=QProgressBar();ll.addWidget(self.progress);self.progress_note=QLabel('대기');self.progress_note.setWordWrap(True);ll.addWidget(self.progress_note)
        self._stage_info=None;self._stage_at=time.perf_counter();self.progress_timer=QTimer(self);self.progress_timer.timeout.connect(self.refresh_progress);self.progress_timer.start(500);main.addWidget(left)
        right=QWidget();rl=QVBoxLayout(right);maskbar=QHBoxLayout();maskbar.addWidget(QLabel('마스크'));self.brushmode=QComboBox();self.brushmode.addItems(['빨강: 눈','보라: 입','파랑: 중요 윤곽','노랑: 디테일','지우개','청록: 손·손가락','주황: 볼·턱선']);maskbar.addWidget(self.brushmode);maskbar.addWidget(QLabel('붓 크기'));brush=QSpinBox();brush.setRange(1,60);brush.setValue(12);maskbar.addWidget(brush)
        self.source=PaintPane();self.brushmode.currentIndexChanged.connect(lambda i:setattr(self.source,'value',([255,128,0] if self.source.detail_layer else [255,192,128,64,0,96,160])[max(0,i)]));brush.valueChanged.connect(lambda v:setattr(self.source,'brush',v))
        for label,callback in [('되돌리기',self.source.undo),('지우기',self.source.clear),('마스크 열기',self.load_mask)]:
            button=QPushButton(label);button.clicked.connect(callback);maskbar.addWidget(button)
        rl.addLayout(maskbar)
        detailbar=QHBoxLayout();self.mask_layer=QComboBox();self.mask_layer.addItems(['매칭: 눈·입·윤곽','전처리: 원본 복원·제외']);detailbar.addWidget(self.mask_layer)
        self.mask_layer.currentIndexChanged.connect(self.select_mask_layer)
        detailbutton=QPushButton('전처리 마스크 열기');detailbutton.clicked.connect(self.load_detail_mask);detailbar.addWidget(detailbutton);rl.addLayout(detailbar)
        previews=QSplitter();sourcepanel=QWidget();sl=QVBoxLayout(sourcepanel);sl.addWidget(QLabel('1. 원본 / 마스크 칠하기'));sl.addWidget(self.source,1);previews.addWidget(sourcepanel)
        self.tabs=QTabWidget();self.panes={}
        for key,title in [('line','2. 선화'),('thin','3. 세선화'),('aa','4. AA'),('before_templates','후처리 보정 전'),('feature_detail','원본 부위 선화'),('mesh','주요 윤곽'),('omitted','생략한 선'),('hand_bridges','손 연결 안내선'),('route_map','경로·접합부'),('part_main','부위 주요선'),('part_detail','부위 세부선'),('part_jaw','볼·턱선'),('part_hand','손끝·경계'),('part_eye','눈꺼풀·홍채'),('grid','매칭 위치')]:
            self.panes[key]=ImagePane();self.tabs.addTab(self.panes[key],title)
        self.text=QPlainTextEdit();self.text.setReadOnly(True);self.text.setLineWrapMode(QPlainTextEdit.NoWrap);self.tabs.addTab(self.text,'텍스트');previews.addWidget(self.tabs);previews.setSizes([430,570]);rl.addWidget(previews,1)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumHeight(110);rl.addWidget(self.log);main.addWidget(right);main.setSizes([390,1090]);self.set_parameters(default_parameters())
    def parameters(self):
        d={}
        for k,w in self.widgets.items():
            if isinstance(w,QCheckBox):d[k]=w.isChecked()
            elif isinstance(w,(QSpinBox,QDoubleSpinBox)):d[k]=w.value()
            elif isinstance(w,QComboBox):d[k]=w.currentData()
            else:d[k]=w.text()
        return normalize_params(d)
    def set_parameters(self,values):
        d=normalize_params(values)
        for k,w in self.widgets.items():
            w.blockSignals(True)
            if isinstance(w,QCheckBox):w.setChecked(d[k])
            elif isinstance(w,(QSpinBox,QDoubleSpinBox)):w.setValue(d[k])
            elif isinstance(w,QComboBox):w.setCurrentIndex(w.findData(d[k]))
            else:w.setText(str(d[k]))
            w.blockSignals(False)
        self.sync_enabled()
    def sync_enabled(self,*_):
        if len(self.widgets)!=len(REGISTRY):return
        p=self.parameters()
        for k in ['tone_ceiling','tone_gamma','tone_pattern']:self.rows[k].setEnabled(not p['bg_mode'].startswith('0'))
        rules={'kmeans_k':'K-means' in p['line_method'],'global_y_shift':not p['auto_phase'],'y_shift_penalty':p['y_tolerance']>0,
               'eye_char_w':p['use_roi'],'eye_spatial':p['use_roi'],'roi_override':p['use_roi'],'tone_weight':not p['bg_mode'].startswith('0'),'contrast':not p['bg_mode'].startswith('0'),'brightness':not p['bg_mode'].startswith('0')}
        rules['threshold']='K-means' not in p['line_method']
        rules['thickness']=p['line_method'] not in ['Semantic Photo 1','Semantic Photo 2','Canny (Hard Edges)','Segmentation (K-means)','Adaptive Threshold','Simple (Grayscale)']
        rules['clean']='None' not in p['thin_method']
        rules['corpus_path']=p['corpus_context_w']>0 or p['frequency_source']=='HukuTemp latest'
        rules['recommendation_path']=p['recommendation_w']>0
        rules['feature_mode']=p['use_roi']
        early=p['use_roi'] and p['feature_mode']!='끄기' and p['template_stage']=='눈 우선 배치'
        rules['template_stage']=p['use_roi'] and p['feature_mode']!='끄기'
        for k in ['eye_y_search','feature_parts','feature_filter','feature_multimetric','feature_adoption']:rules[k]=early
        rules['eye_frame']=early
        rules['hook_extra']=p['path_weight']>0 and p['mesh_enabled'] and p['straight_w']>0 and p['y_tolerance']>0
        rules['path_review']=p['path_weight']>0 or p['junction_weight']>0
        rules['part_mode']=p['use_roi']
        for k in ['part_eye_w','part_jaw_w','part_hand_w','part_auto','part_detail']:
            rules[k]=p['use_roi'] and (p['part_mode']=='형태 우선' or p['part_mode']=='균형' and p['mesh_enabled'])
        rules['region_tone']=p['bg_mode'].startswith('2') and p['tone_weight']>0
        rules['feature_part_rule']=early and p['feature_parts']
        rules['eye_region_layout']=p['use_roi'] and p['eye_spatial']
        rules['eye_style']=p['use_roi']
        rules['feature_candidates']=early and p['feature_filter']
        for k in ['preprocess_scope','feature_detail_threshold']:rules[k]=p['feature_preprocess']!='끄기'
        rules['template_strength']=p['use_roi'] and p['feature_mode']!='끄기'
        for k in ['template_strength','template_min_fit','template_path','template_sources','template_margin']:rules[k]=p['use_roi'] and p['feature_mode']!='끄기'
        rules['template_max_edits']=p['use_roi'] and p['feature_mode']=='템플릿 + 문자 조정'
        for k in ['roi_pha_w','roi_den_w','roi_mis_w','roi_frq_w']:
            rules[k]=p['use_roi'] and p['roi_override'];self.rows[k].setVisible(p['roi_override']);self.labels[k].setVisible(p['roi_override'])
        for k in ['detail_budget','detail_weight','straight_w','omission_w']:rules[k]=p['mesh_enabled']
        for k,v in rules.items():self.rows[k].setEnabled(v)
        if hasattr(self,'source'):self.source.enabled=p['use_roi'] or self.source.detail_layer;self.source.update_mask()
    def choose_file(self,key):
        path,_=QFileDialog.getOpenFileName(self,REGISTRY[key][1],str(ROOT))
        if path:self.widgets[key].setText(path)
    def load_source(self,path):self.path=Path(path);self.rgb=read_rgb(path);self.source.set_source(self.rgb);self.result=None
    def load_image(self):
        path,_=QFileDialog.getOpenFileName(self,'이미지 열기',str(ROOT.parent/'Images'),'Images (*.png *.jpg *.jpeg *.webp *.avif *.bmp)')
        if path:
            try:self.load_source(path)
            except Exception as e:self.error(str(e))
    def select_mask_layer(self,index):
        self.source.detail_layer=index==1;self.brushmode.blockSignals(True);self.brushmode.clear()
        self.brushmode.addItems(['초록: 원본 복원','회색: 복원 제외','지우개'] if index else ['빨강: 눈','보라: 입','파랑: 중요 윤곽','노랑: 디테일','지우개','청록: 손·손가락','주황: 볼·턱선'])
        self.brushmode.setCurrentIndex(0);self.source.value=255;self.brushmode.blockSignals(False);self.sync_enabled()
    def load_detail_mask(self):
        if self.rgb is None:return self.error('이미지를 먼저 여세요.')
        path,_=QFileDialog.getOpenFileName(self,'전처리 마스크 열기',str(ROOT),'Images (*.png *.bmp)')
        if path:
            mask=np.array(Image.open(path).convert('L'))
            if mask.shape!=self.rgb.shape[:2]:return self.error('마스크 크기는 원본과 같아야 합니다.')
            self.source.detail_mask=mask;self.mask_layer.setCurrentIndex(1);self.source.update_mask()
    def load_mask(self):
        if self.rgb is None:return self.error('이미지를 먼저 여세요.')
        path,_=QFileDialog.getOpenFileName(self,'마스크 열기',str(ROOT),'PNG (*.png)')
        if path:
            mask=np.array(Image.open(path).convert('L'))
            if mask.shape!=self.rgb.shape[:2]:return self.error('마스크 크기는 원본과 같아야 합니다.')
            self.source.mask=mask;self.source.update_mask()
    def load_settings(self):
        path,_=QFileDialog.getOpenFileName(self,'설정 불러오기',str(ROOT),'JSON (*.json)')
        if path:
            try:
                data=json.loads(Path(path).read_text(encoding='utf-8'));self.set_parameters(data.get('parameters',data))
            except Exception as e:self.error(str(e))
    def save_settings(self):
        path,_=QFileDialog.getSaveFileName(self,'설정 저장',str(ROOT/'settings.json'),'JSON (*.json)')
        if path:Path(path).write_text(json.dumps(self.parameters(),ensure_ascii=False,indent=2),encoding='utf-8')
    def generate(self):
        if self.rgb is None:return self.error('이미지를 먼저 여세요.')
        if self.job and self.job.isRunning():return
        try:
            self.result=None;self.job=Job(self.rgb,self.source.mask,self.parameters(),self,detail_mask=self.source.detail_mask);self.job.stage.connect(self.accept_stage);self.job.preview.connect(self.accept_preview);self.job.log.connect(self.log.appendPlainText);self.job.failed.connect(self.error);self.job.done.connect(self.accept_result);self.job.finished.connect(self.job_finished);self.set_busy(True);self.job.start()
        except Exception as e:self.error(str(e))
    def set_busy(self,busy):
        for widget in self.toolbar_buttons+[self.toolbox,self.preset,self.source,self.brushmode,self.generate_button,self.preprocess_compare_button]:widget.setEnabled(not busy)
    def job_finished(self):
        self.set_busy(False)
        if self.result is None:self._stage_info=None;self.progress.setRange(0,1);self.progress.setValue(0);self.progress_note.setText('중지 또는 오류 · 완료한 중간 이미지는 유지됩니다.')
    def accept_preview(self,name,array):
        self.panes[name].show_array(array);self.tabs.setCurrentWidget(self.panes[name])
    def accept_stage(self,info):
        self._stage_info=info;self._stage_at=time.perf_counter();total=info['total']
        self.progress.setRange(0,total or 0);self.progress.setValue(info['current']);self.progress.setFormat('%v / %m' if total else '');self.refresh_progress()
    def refresh_progress(self):
        info=self._stage_info
        if info is None:return
        extra=0 if info['stage']=='완료' else time.perf_counter()-self._stage_at
        label=f"{info['stage']} · 단계 경과 {info['elapsed']+extra:.0f}초"
        if info['remaining'] is not None and info['current']<info['total']:label+=f" · 예상 잔여 약 {max(0,info['remaining']-extra):.0f}초"
        self.progress_note.setText(label)
    def sweep_preprocess(self):
        if self.rgb is None:return self.error('이미지를 먼저 여세요.')
        SweepDialog(self,preprocess_only=True).exec_()
    def accept_result(self,result):
        self.result=result
        for key,pane in self.panes.items():
            a=result.get(key,result['layers'].get(key))
            if a is not None:pane.show_array(a)
            else:pane.full=None;pane.clear()
        self.text.setPlainText(result['text']);fid=QFontDatabase.addApplicationFont(result['metadata']['parameters']['font_path']);families=QFontDatabase.applicationFontFamilies(fid)
        if families:f=QFont(families[0]);f.setPixelSize(result['metadata']['font_size']);self.text.setFont(f)
        self.tabs.setCurrentWidget(self.panes['aa']);self.log.appendPlainText(f"완료 · {result['metadata']['seconds']:.1f}초 · {result['metadata']['parameters']['p_method']}")
        report=result['metadata'].get('path_review',{})
        if report:
            self.log.appendPlainText(f"경로 {report['tracks']}개 · 접합 후보 {report['junctions']}개 · 배치 변경 {report['accepted']}구간")
        parts=result['metadata'].get('part_review',{})
        if 'primary' in parts:
            n=parts['changes']
            self.log.appendPlainText(f"부위별 재구성 · 눈 {n['eye']}구간 · 볼과 턱 {n['jaw']}구간 · 손 {n['hand']}구간")
        frame=result['metadata'].get('eye_frame',{})
        if frame:
            self.log.appendPlainText(f"눈 기준 배율 {frame['scale']:.3f} · 회전 {frame['angle']}°")
        for item in result['metadata'].get('feature_templates',[]):
            name='눈' if item['kind']=='eye' else '입';message=(f"적용 · 문자 {len(item['edits'])}개 변경" if item['status']=='applied' else '기존 매칭 유지 · '+item['reason'])
            self.log.appendPlainText(name+' 템플릿: '+message)
    def save_output(self):
        if self.result is None:return self.error('먼저 AA를 생성하세요.')
        directory=QFileDialog.getExistingDirectory(self,'저장 폴더',str(ROOT))
        if directory:
            self.result['metadata']['source']=str(self.path);save_result(self.result,directory,self.path.stem);self.log.appendPlainText('AA·선화·마스크·설정을 저장했습니다.')
    def sweep(self):
        if self.rgb is None:return self.error('이미지를 먼저 여세요.')
        if self.job and self.job.isRunning():self.log.appendPlainText('진행 중인 생성이 끝난 뒤 비교할 수 있습니다.');return
        SweepDialog(self).exec_()
    def compare_lines(self):
        if self.rgb is None:return self.error('이미지를 먼저 여세요.')
        if self.job and self.job.isRunning():self.log.appendPlainText('진행 중인 생성이 끝난 뒤 비교할 수 있습니다.');return
        if getattr(self,'compare_job',None) and self.compare_job.isRunning():return
        p=self.parameters();self.compare_job=CompareWorker(self.rgb,p['text_lines'],p['font_size'],self);self.compare_job.completed.connect(self.show_comparison);self.compare_job.failed.connect(self.error);self.compare_job.start()
    def show_comparison(self,im,settings):
        dialog=QDialog(self);dialog.setWindowTitle('선화 비교');layout=QVBoxLayout(dialog);scroll=QScrollArea();label=QLabel();label.setPixmap(pixmap(np.array(im.convert('RGB'))));scroll.setWidget(label);layout.addWidget(scroll);choice=QComboBox();choice.addItems([s['line_method'] for s in settings]);layout.addWidget(choice);button=QPushButton('선택한 전처리 적용');layout.addWidget(button)
        def use():
            selected=settings[choice.currentIndex()];p=self.parameters();p.update({k:selected[k] for k in ['line_method','threshold','thickness']});self.set_parameters(p);dialog.accept()
        button.clicked.connect(use);dialog.resize(1200,850);dialog.exec_()
    def error(self,s):self.log.appendPlainText('오류: '+s);QMessageBox.warning(self,'확인',s)
    def closeEvent(self,event):
        if self.job and self.job.isRunning():self.job.cancel();self.job.wait()
        if getattr(self,'compare_job',None) and self.compare_job.isRunning():self.compare_job.wait()
        super().closeEvent(event)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input');ap.add_argument('--output',default=str(ROOT/'output'));ap.add_argument('--params');ap.add_argument('--mask');ap.add_argument('--detail-mask');ap.add_argument('--lines',type=int);ap.add_argument('--preset',choices=list(PRESETS),default='자동');ap.add_argument('--preprocess-only',action='store_true',help='선화와 세선화 이미지만 저장');args=ap.parse_args()
    if args.input:
        p=preset_parameters(args.preset)
        if args.params:
            data=json.loads(Path(args.params).read_text(encoding='utf-8'));p.update(data.get('parameters',data))
        if args.lines is not None:p['text_lines']=args.lines
        mask=np.array(Image.open(args.mask).convert('L')) if args.mask else None
        if mask is not None and mask.shape!=read_rgb(args.input).shape[:2]:ap.error('마스크 크기는 입력 이미지와 같아야 합니다.')
        detail=np.array(Image.open(args.detail_mask).convert('L')) if args.detail_mask else None
        if detail is not None and detail.shape!=read_rgb(args.input).shape[:2]:ap.error('전처리 마스크 크기는 입력 이미지와 같아야 합니다.')
        if args.preprocess_only:
            result=execute(SJISPipeline(),read_rgb(args.input),mask,p,detail_mask=detail,preprocess_only=True);out=Path(args.output);out.mkdir(parents=True,exist_ok=True);stem=Path(args.input).stem
            for key in ['line','thin']:Image.fromarray(result[key]).save(out/(stem+'.'+key+'.png'))
            (out/(stem+'.preprocess.json')).write_text(json.dumps(result['metadata'],ensure_ascii=False,indent=2),encoding='utf-8');meta=result['metadata']
        else:_,_,meta=generate_file(SJISPipeline(),args.input,args.output,normalize_params(p),mask,detail_mask=detail)
        print(json.dumps(dict(seconds=meta['seconds'],output=args.output)));return
    app=QApplication(sys.argv[:1]);font=Path('C:/Windows/Fonts/malgun.ttf')
    if font.exists():QFontDatabase.addApplicationFont(str(font));app.setFont(QFont('Malgun Gothic',9))
    win=SJISApp();win.show();sys.exit(app.exec_())

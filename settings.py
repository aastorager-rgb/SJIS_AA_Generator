"""One parameter registry for GUI, batch and sweep. Derived settings are not editable twice."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CUSTOM="．，‘’“”¨･…：；ﾟ°｡。~`！∫λ〝?"
# key, Korean label, default, range or choices, explanation
GROUPS={
'입력·선화':[
 ('text_lines','출력 행 수',30,(3,120,1),'최종 AA의 행 수'),
 ('font_size','글자 크기',16,[12,16],'행 높이는 글자 크기+2px로 고정'),
 ('line_method','선화 방식','Auto (type-aware)',['Auto (type-aware)','Ink Centerline','Soft AA Centerline','Illustration Hybrid','Dark Stroke + Color Boundary','Photo Structure','Photo Detail 018','Semantic Photo 1','Semantic Photo 2','Canny (Hard Edges)','Flow-guided DoG','Segmentation (K-means)','Adaptive Threshold','XDoG (Soft Sketch)','Laplacian (Brush/Ink)','Sobel (Directional Edge)','Simple (Grayscale)'],'사진과 선화에 맞는 전처리; 0.1.7.5의 추출 방식도 유지'),
 ('threshold','추출 임계값',115,(0,255,1),'선화 방식에 따른 선 검출 강도'),
 ('thickness','추출 선 굵기',1.,(.3,4.,.1),'전처리 단계의 굵기/평활화'),
 ('kmeans_k','분할 색 수',4,(2,12,1),'K-means에서만 적용'),
 ('thin_method','세선화','Zhang-Suen',['Zhang-Suen','Guo-hall','K3M','None (No Thinning)'],'KNN/K3N과 구분한 실제 thinning 구현'),
 ('clean','작은 점 제거',.3,(0.,2.,.1),'짧은 고립 성분 제거; 보호 마스크 안은 복구')],
'배치·정렬':[
 ('p_method','배치 방식','Web-safe DP',['Web-safe DP','Sequential','Score-Priority'],'전체 행 최적화 / 짧은 구간 순차 배치 / 높은 점수 획 우선'),
 ('top_k','위치별 후보 수',12,(4,64,4),'곧은 선과 폭 보정 문자는 항상 포함'),
 ('y_tolerance','Y 허용치(px)',2,(0,4,1),'행에 속한 목표 선의 세로 매칭 오차. 직선 높이 보정도 같은 허용치를 사용'),
 ('y_shift_penalty','Y 이동 비용',.5,(0.,5.,.1),'세로 오차 1px당 비용; 문자를 임의로 움직여 렌더링하지 않음'),
 ('auto_phase','전체 행 위치 자동 선택',False,None,'켜면 수동 전체 Y 이동값은 적용하지 않음'),
 ('global_y_shift','전체 Y 이동(px)',0,(-18,18,1),'목표 선화 전체의 행 정렬'),
 ('x_tolerance','가로 누적 오차 한도(px)',2,(0,2,1),'실제 글자 위치와 원래 목표 위치의 차이를 매 위치에서 제한. 점으로 맞추기보다 가까운 폭과 공백 조합 우선'),
 ('connect_w','위·아래 획 연결',2.,(0.,8.,.2),'문자 이름이 아닌 실제 획 끝 위치로 평가; 아래 줄 재검토에서도 같은 강도 사용'),
 ('context_w','넓은 영역의 선 방향',.6,(0.,1.,.1),'현재 칸 주변의 방향 정보를 사용'),
 ('context_passes','아랫줄 연결 재검토',1,(0,2,1),'최초 배치 후 아래 줄과의 연결을 다시 평가')],
'문자 매칭':[
 ('phase_w','방향 불일치 비용',1.2,(0.,5.,.1),'목표 선과 글자 획의 방향 차이'),
 ('density_w','추가 골격 획 비용',.45,(0.,3.,.05),'가늘게 만든 문자 골격에서 남는 불필요한 획'),
 ('missing_w','빠진 목표 획 비용',.25,(0.,3.,.05),'문자로 표현되지 않은 목표 선'),
 ('distance_w','거리 불일치 비용',.65,(0.,3.,.05),'실제 가중치는 추가 골격 비용에 합산됨; 기존 설정 호환용'),
 ('ink_w','실제 잉크 과다 비용',.2,(0.,3.,.1),'세선화 전의 굵기와 삐져나온 잉크를 평가'),
 ('width_w','굵은 문자 비용',.4,(0.,3.,.1),'목표가 가는 선인데 굵은 문자가 선택되는 경향 억제'),
 ('freq_w','문자 빈도 비중',.8,(0.,3.,.1),'선화와 겹치는 후보의 사용 빈도'),
 ('frequency_source','빈도 자료','CSV',['CSV','HukuTemp latest'],'CSV frequency 또는 최신 HukuTemp 표본의 문자 빈도'),
 ('dot_penalty','점 계열 비용',2.,(0.,10.,.5),'폭 보정 점과 점 계열 문자 과사용 억제'),
 ('custom_penalty','사용자 문자 비용',4.,(0.,15.,.5),'아래 목록의 문자당 비용'),
 ('custom_chars','비용 적용 문자',CUSTOM,'text','문자 조합에도 구성 문자별로 적용'),
 ('recommendation_w','이미지 기반 문자 추천',.6,(0.,2.,.1),'기존 AA 렌더링 자료로 학습한 국소 영상 추천'),
 ('corpus_context_w','Huku 연속 문자 추천',.35,(0.,2.,.05),'최신 AA 표본에서 관찰한 인접 문자 조합; 영상 겹침이 있어야 반영')],
'눈·팔레트':[
 ('use_roi','마스크 적용',True,None,'끄더라도 칠한 마스크는 보존'),
 ('eye_char_w','눈 문자 가중치',24.,(0.,200.,1.),'빨간 마스크와 실제 잉크가 겹치는 눈 팔레트 문자에 적용'),
 ('eye_spatial','눈 내부 위치 구분',True,None,'선택한 분할 방식으로 각 눈 안의 문자 위치 역할을 적용'),
 ('eye_region_layout','눈 위치 분할','크기별 3단계',['크기별 3단계','기존 5구역'],'큰 눈은 상·중·하 × 좌·중·우. 높이가 2행 이하이면 중단을 비우고 상·하로 분할'),
 ('eye_style','눈 표현 계열','혼합',['혼합','실재 인물형','그림형'],'검토한 눈 문자열의 계열. 사진 자동 판별이 아니며 입 템플릿에는 영향 없음'),
 ('roi_override','눈 영역 매칭 비용 별도 지정',False,None,'끄면 아래 비용은 전체 문자 매칭 값을 그대로 사용'),
 ('roi_pha_w','눈 방향 비용',1.2,(0.,5.,.1),'눈 영역에만 적용하는 방향 비용'),
 ('roi_den_w','눈 추가 획 비용',.45,(0.,3.,.05),'눈 영역에만 적용하는 골격 비용'),
 ('roi_mis_w','눈 누락 비용',.25,(0.,3.,.05),'눈 영역에만 적용하는 누락 비용'),
 ('roi_frq_w','눈 빈도 비중',.8,(0.,3.,.1),'눈 영역에만 적용하는 빈도 비중'),
 ('macros','짧은 문자 조합 후보',True,None,'팔레트 및 최신 AA에서 추출한 검증 가능한 문자 조합')],
'눈·입 템플릿':[
 ('feature_mode','ROI 템플릿 적용','끄기',['끄기','원형 템플릿','템플릿 + 문자 조정'],'빨강=눈, 보라=입. 한 눈씩 나눠 칠하고 기존 결과와 비교하세요'),
 ('template_sources','템플릿 묶음','HukuTemp + 강좌·팔레트',['HukuTemp + 강좌·팔레트','HukuTemp','강좌·팔레트'],'매칭에 사용할 원형 묶음 선택. 문자와 위치 자료만 포함'),
 ('template_margin','영역 밖 허용 여백(px)',3,(0,8,1),'템플릿 잉크가 들어갈 경계 여백. 완성 후 보정은 여백 밖 픽셀 보존; 눈 우선 배치는 주변을 새로 채움'),
 ('template_strength','형태 우선 허용량',.08,(0.,.25,.01),'템플릿 형태를 유지하기 위해 허용하는 국소 선 일치도 감소량. 0이면 모양 점수가 좋아질 때만 적용'),
 ('template_min_fit','최소 선 일치도',.55,(.2,.95,.05),'이 값보다 낮은 템플릿은 적용하지 않고 기존 매칭 유지'),
 ('template_max_edits','변경 가능한 문자 수',2,(0,2,1),'같은 폭·비슷한 역할의 문자만 교체. 위아래 위치와 다른 문자의 간격 보존'),
 ('template_path','눈·입 템플릿 자료',str(ROOT/'models/feature_templates.json'),'file','매칭 문자·상대 위치·역할을 담은 템플릿')],
'윤곽·생략':[
 ('mesh_enabled','주요 윤곽과 디테일 분리',True,None,'기하학적 경로 분류; 파랑은 중요 윤곽 보호, 노랑은 디테일'),
 ('detail_budget','디테일 보존량',.4,(0.,1.,.05),'주요 윤곽을 제외한 디테일 경로의 픽셀 예산'),
 ('detail_weight','남긴 디테일 강도',.7,(0.,1.,.05),'남긴 선을 얼마나 강하게 문자와 매칭할지 결정'),
 ('straight_w','곧은 선 우선',3.,(0.,6.,.5),'긴 수평·수직선 안에서 삐침 문자 억제'),
 ('omission_w','무리한 연결 생략',.8,(0.,3.,.1),'잘 맞지 않는 글자를 억지로 채우는 데 드는 비용')],
'명암':[
 ('bg_mode','명암 표현','0: Line-art Only',['0: Line-art Only','1: Full Area','2: Fill Empty'],'선만 / 전체 명암 고려 / 빈 영역만 채우기'),
 ('tone_pattern','명암 무늬','점·교대 조합',['점·교대 조합','선 해칭 포함'],'HukuTemp에서 확인한 점·콜론·세미콜론·i의 교대 조합. 선 해칭은 /·ニ·ﾆ·二·三 추가'),
 ('tone_weight','명암 농도 비율',.8,(0.,1.,.05),'최대 명암 농도에 곱하는 0~1 비율. 일반 문자 매칭 비용과 분리'),
 ('tone_ceiling','최대 명암 농도',.18,(.02,.35,.01),'검정 입력의 최대 실제 잉크 비율. 옅은 AA 권장값 0.12~0.18'),
 ('tone_gamma','밝은 명암 생략',1.35,(.6,3.,.05),'1보다 크면 밝은 부분은 더 옅게 유지하고 어두운 부분을 점진적으로 표현'),
 ('contrast','명암 대비',1.,(.2,3.,.1),'명암 채널에만 적용; 원본 선화 추출 임계값과 별개'),
 ('brightness','명암 밝기',0.,(-1.,1.,.05),'명암 채널에만 적용')],
'파일':[
 ('font_path','폰트',str(ROOT/'Saitamaar.ttf'),'file','실제 글자 폭과 높이를 계산하는 폰트'),
 ('char_csv','문자 목록 CSV',str(ROOT/'char_list_1500.csv'),'file','후보 문자와 기존 frequency 자료'),
 ('palette_path','팔레트 JSON',str(ROOT/'refined_palette.json'),'file','문자 역할과 조합. Huku 추천 모델과 별도'),
 ('corpus_path','Huku 추천 자료',str(ROOT/'models/huku_style.json'),'file','중복 제거한 최신 AA 표본 통계'),
 ('recommendation_path','영상 추천 모델',str(ROOT/'models/context_recommender.npz'),'file','기존 국소 영상 추천 모델')]
}
GROUPS['손·손가락']=[
 ('hand_connect_w','손가락 연결 우선',3.,(0.,8.,.5),'청록 손 마스크 안에서 마주 보는 끊긴 윤곽을 연결하고 문자 연결을 우선. 0이면 끄기'),
 ('hand_gap_px','연결할 끊김 최대(px)',9,(2,18,1),'출력 이미지 기준 거리. 서로 옆에 있는 손가락 사이를 가로지르는 연결은 제외'),
 ('hand_shape_relax','손 안의 선 오차 허용',.35,(0.,.8,.05),'연결을 살리기 위해 손 영역에서 추가 획·방향 비용을 일부 완화')]
GROUPS['눈 우선·원본 디테일']=[
 ('template_stage','템플릿 배치 시점','완성 후 보정',['완성 후 보정','눈 우선 배치'],'눈·입을 먼저 고정하면 해당 행의 주변은 예약 위치를 지키는 DP로 채움'),
 ('eye_y_search','눈 기준 Y 탐색(px)',9,(0,9,1),'눈 우선 배치에서 전체 목표를 함께 이동. 두 눈·얼굴의 상대 높이는 유지'),
 ('feature_parts','원형과 부위 조합',True,None,'공통 하부의 다른 상부 또는 선택한 실험 조합을 최대 32개 추가; 출처 기록'),
 ('feature_part_rule','부위 조합 기준','실제 공통 하부',['실제 공통 하부','폭 기반 실험 조합'],'기본은 같은 하부가 실제 쓰인 다른 상부 원형을 추가. 실험 모드는 비슷한 폭의 미관측 조합도 허용'),
 ('feature_filter','형태 정보로 후보 줄이기',True,None,'크기·상단 기울기·아래쪽 잉크 중심으로 분류. 시선 인식 모델은 아님'),
 ('feature_candidates','분류 후 원형 후보 수',24,(8,144,8),'부위 조합을 더하기 전 원형 후보 상한'),
 ('feature_multimetric','거리·방향·중심도 평가',True,None,'후보 순위에 F1 외 평균 거리, 선 방향, 아래쪽 잉크 중심을 함께 사용'),
 ('feature_adoption','눈 우선 채택 기준','국소 매칭과 비교',['국소 매칭과 비교','형태 우선'],'부위만 일반 문자로 먼저 가늠해 더 좋은 복원을 보호. 형태 우선은 최소 일치도만 적용'),
 ('feature_preprocess','원본 부위 전처리','끄기',['끄기','유형별 자동','원본 중심선','원본 중심선 + 미세선'],'원본 부위를 3배 작업 크기에서 추출 후 축소. 자동은 밝은 무채색 선화를 기존 처리로 유지'),
 ('preprocess_scope','원본 복원 영역','눈·입 자동',['눈·입 자동','별도 마스크'],'자동은 눈·입 위치를 빌려 사용. 별도는 초록 복원 마스크만 사용; 회색은 복원 제외'),
 ('feature_detail_threshold','부위 추출 강도 기준',18.,(6.,48.,2.),'높을수록 대비가 강한 획만 남김'),
 ('mask_restore_small','매칭 마스크 안 작은 획 보호',True,None,'기존 작은 성분 제거의 예외 처리. 원본 부위 추출과는 별도'),
 ('groove_cleanup','어두운 주름의 좁은 고리 정리',False,None,'눈·입 밖에서 길고 좁으며 내부가 어두운 고리만 중심선으로 대체')]
GROUPS['경로와 접합부']=[
 ('hook_extra','긴 가로선 추가 허용(px)',1,(0,2,1),'冖·￢가 3개 이상 반복된 긴 직선만 Y 허용치에 더합니다. Y 허용치가 0이면 보정하지 않습니다.'),
 ('path_weight','여러 줄의 선 연결',1.,(0.,2.,.1),'긴 경로의 기울기와 HukuTemp의 실제 행간 이동량을 반영합니다. 0이면 끕니다.'),
 ('junction_weight','접합부 형태',1.,(0.,2.,.1),'갈림점과 두 선이 모이는 부분에서 HukuTemp 문자 조합을 우선합니다.'),
 ('path_review','부분 재검수',True,None,'기존 배치와 후보 배치를 구간별로 비교하여 선을 잃거나 잉크가 과해지면 원래 구간을 유지합니다.'),
 ('eye_frame','양눈 기준 구도 탐색',False,None,'눈 우선 배치에서 두 눈의 크기와 기울기를 함께 탐색합니다. 행 수를 고정한 채 전체 그림이 조금 회전·확대·축소될 수 있습니다.'),
 ('region_tone','영역별 반복 명암',False,None,'빈 영역 채우기에서 같은 영역의 패턴과 시작 위치를 일정하게 맞춥니다.')]
GROUPS['부위별 재구성']=[
 ('part_mode','부위별 재구성','균형',['끄기','균형','형태 우선'],'균형은 주요 윤곽 분리가 켜졌을 때만 작동합니다. 형태 우선은 AA 복원에서도 직접 적용합니다. 끄기는 0.2.7 배치를 유지합니다.'),
 ('part_eye_w','눈꺼풀·홍채',1.,(0.,2.,.1),'빨강 눈 영역의 윗선과 홍채를 보강합니다. 이미 예약된 눈은 유지합니다. 0은 끄기입니다.'),
 ('part_jaw_w','볼·턱선',1.,(0.,2.,.1),'양눈 또는 한 눈과 입의 위치로 턱선을 추적합니다. 주황 마스크를 그리면 그 범위만 사용합니다.'),
 ('part_hand_w','손끝·손가락 경계',1.,(0.,2.,.1),'청록 영역의 외곽과 평행한 경계, 끝의 굴곡을 보강합니다. 0은 끄기입니다.'),
 ('part_detail','부위 안의 세부선 비중',.35,(0.,1.,.05),'작을수록 잔주름이나 짧은 내부 획을 생략합니다. 원본 선화는 유지합니다.'),
 ('part_auto','사진에서 양눈 자동 추정',False,None,'빨강 마스크가 없으면 사진에서 두 눈 후보를 탐색합니다. 문자 재구성에만 사용하며 잘못 검출되면 직접 칠하세요.')]
REGISTRY={r[0]:r for group in GROUPS.values() for r in group}
# distance_w is mathematically identical to the excess skeleton cost in 0.2.0.
# Consolidate the controls rather than showing two sliders for the same score.
GROUPS['문자 매칭']=[r for r in GROUPS['문자 매칭'] if r[0]!='distance_w']
GROUPS['문자 매칭']=[(r[0],r[1],1.1,r[3],r[4]) if r[0]=='density_w' else r for r in GROUPS['문자 매칭']]
REGISTRY={r[0]:r for group in GROUPS.values() for r in group}
def default_parameters():
    d={k:r[2] for k,r in REGISTRY.items()}
    d.update(row_height=18,encoding='cp932',char_tone='',distance_w=0.,palette_weight=0.,prior_w=0.,layer_separation=True,simplify=0.,axis_snap=2)
    d['roi_den_w']=1.1
    return d
def normalize_params(values=None):
    values=dict(values or {});d=default_parameters()
    unknown=set(values)-set(d)
    if unknown:raise ValueError('알 수 없거나 제거된 설정: '+', '.join(sorted(unknown)))
    # Saved metadata may contain these constants, but neither CLI nor GUI may
    # revive hidden 0.2.0 controls with values the unified panel cannot display.
    for k in ['palette_weight','prior_w','layer_separation','simplify','encoding']:
        if k in values and values[k]!=d[k]:
            raise ValueError('0.2.8에서 별도로 조절하지 않는 설정: '+k)
    d.update(values)
    if d['tone_weight']>1:d['tone_weight']=1. # Compatibility with saved 0~2 tone weights.
    # Legacy excess/distance weights are merged once, never applied twice.
    if d['distance_w']:
        d['density_w']+=d['distance_w'];d['distance_w']=0.
    for k,r in REGISTRY.items():
        value=d[k];spec=r[3]
        if isinstance(r[2],bool):
            if not isinstance(value,bool):raise ValueError(r[1]+' 값은 true 또는 false여야 합니다.')
        elif isinstance(spec,tuple):
            value=int(value) if isinstance(r[2],int) and not isinstance(r[2],bool) else float(value)
            if not spec[0]<=value<=spec[1]:raise ValueError(f'{r[1]} 범위: {spec[0]}~{spec[1]}')
            d[k]=value
        elif isinstance(spec,list) and value not in spec:raise ValueError(f'{r[1]} 값 오류: {value}')
    d['row_height']=d['font_size']+2;d['axis_snap']=d['y_tolerance'] if d['straight_w']>0 else 0
    if d['auto_phase']:d['global_y_shift']=0
    if not d['roi_override']:
        for a,b in [('roi_pha_w','phase_w'),('roi_den_w','density_w'),('roi_mis_w','missing_w'),('roi_frq_w','freq_w')]:d[a]=d[b]
    return d
PRESETS={
 '자동':dict(line_method='Auto (type-aware)',threshold=115,thickness=1.,clean=.3),
 '선화':dict(line_method='Ink Centerline',threshold=110,thickness=1.,clean=.2),
 '일러스트':dict(line_method='Soft AA Centerline',threshold=100,thickness=1.,clean=.3),
 '사진':dict(line_method='Semantic Photo 1',threshold=170,thickness=1.,clean=.3,detail_budget=.8),
 '저대비 사진':dict(line_method='Semantic Photo 1',threshold=140,thickness=1.,clean=.3,detail_budget=1.),
 '배경':dict(line_method='Photo Structure',threshold=155,thickness=1.3,clean=.7),
 'AA 복원':dict(line_method='Soft AA Centerline',threshold=140,thickness=.7,clean=.1,font_size=12,thin_method='K3M',mesh_enabled=False,detail_budget=1.,y_tolerance=0)
}
# Keep the template settings used for the 30-line comparisons accessible from
# the main toolbar. The original image-only presets retain their old defaults.
import json
for label,source in [('인물 · 일러스트','illustration'),('인물 · 사진','photo'),('인물 · 저대비 사진','low_contrast')]:
    file=ROOT/'presets'/('eye_first_'+source+'.json')
    PRESETS[label]=dict(json.loads(file.read_text(encoding='utf8')),tone_weight=.3,part_mode='균형')
def preset_parameters(name):return normalize_params(dict(default_parameters(),**PRESETS[name]))

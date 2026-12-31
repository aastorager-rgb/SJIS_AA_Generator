# SJIS AA Generator 0.2.8

사진이나 일러스트에서 선을 추출하고 문자 폭과 획의 방향을 맞춰 Shift_JIS 계열의 아스키 아트(AA)를 만듭니다. [AA_for_ComfyUI](https://github.com/aastorager-rgb/AA_for_ComfyUI)에서 출발한 독립 실행형 프로그램입니다.

## Windows에서 시작하기

1. Python 3.10을 설치하고 저장소의 **Code → Download ZIP**으로 전체 파일을 받아 압축을 풉니다. Git으로 복제해도 됩니다.
2. `run_gui.cmd`가 있는 폴더에서 터미널을 열고 다음 명령을 순서대로 실행합니다.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_gui.cmd
```

다음부터는 `run_gui.cmd`를 더블 클릭하세요. 시작 파일은 `SJIS_AA_Generator_0.2.8.py`입니다. 다른 환경에서 실행할 때도 Python 모듈, 글꼴, CSV, JSON, `models`와 `presets` 폴더를 함께 유지하세요.

## 인물 AA 만들기

1. **이미지 열기**로 원본을 선택하고, **인물 · 일러스트**, **인물 · 사진**, **인물 · 저대비 사진** 중 하나를 선택해 **유형 기본값 적용**을 누릅니다. 세 유형 모두 30행으로 시작합니다.
2. 양쪽 눈은 빨강으로 서로 떨어지게 칠하고 입은 보라, 손은 청록으로 표시합니다. 자동으로 찾은 얼굴 윤곽이 어긋나면 주황으로 원하는 볼과 턱의 경계를 표시하세요.
3. **AA 생성**을 누릅니다. **부위 주요선**과 **부위 세부선**에서 문자 매칭에 사용한 선을 확인합니다. 부위별 재구성은 기본값인 **균형**부터 시도하세요.
4. **AA·이미지·설정 저장**으로 CP932 및 UTF-8 텍스트와 렌더링 이미지, 사용한 설정을 저장합니다.

자세한 설정은 [0.2.8 사용 안내](README.txt)를 참고하세요. 사진 선화 모델 관련 고지는 [Informative Drawings 라이선스](THIRD_PARTY_INFORMATIVE_DRAWINGS_LICENSE.txt)에 있습니다.

## 이전 버전

0.1.x 실행 파일과 기존 데이터는 이전 작업을 위해 남겨 두었습니다. 해당 버전은 `pandas`가 추가로 필요할 수 있습니다.

<details>
<summary>이전 버전 화면과 사용법</summary>

<img width="1920" height="1032" alt="스크린샷 2026-02-28 014553" src="https://github.com/user-attachments/assets/1250daaf-88ea-4702-a942-aaf270f3b1b1" />
1. 이미지 선택
   1-1. 창에 뜬 이미지의 눈 부분에 마스킹 영역 색칠
2. char_list_freq.csv, char_tone.txt, Saitamaar.ttf 다운로드 (아마 HeadKansen도 가능할 듯) 후 선택
3. 이미지 선화 모드 설정 및 파라미터 조정
4. 선화 줄이기 알고리즘 선택
5. 기본 파라미터 조정
6. Generate AA 클릭

</details>

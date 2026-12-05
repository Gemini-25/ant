개미 왕국 — 한글 폰트 자리
==========================

Dear PyGui 의 기본 폰트에는 한글이 없습니다. 화면의 한글이 네모(?)로 보이면
한글 TrueType/OpenType 폰트 파일(.ttf / .otf / .ttc) 하나를 이 폴더에 넣으세요.
예: NanumGothic.ttf, NotoSansKR-Regular.otf, malgun.ttf

폰트를 찾는 순서
  1. 환경변수 ANT_KINGDOM_FONT (폰트 파일 경로)
  2. 이 폴더(ant_kingdom/assets/fonts/)의 *.ttf, *.otf, *.ttc (이름순 첫 파일)
  3. 운영체제 기본 한글 폰트
       Windows : C:/Windows/Fonts/malgun.ttf (맑은 고딕)
       macOS   : /System/Library/Fonts/AppleSDGothicNeo.ttc, /Library/Fonts/AppleGothic.ttf
       Linux   : 나눔고딕, Noto Sans CJK KR, WenQuanYi Zen Hei, `fc-list :lang=ko` 결과
  4. 없으면 기본 폰트로 실행하고 콘솔에 경고를 출력합니다.

폰트 파일은 저장소에 포함하지 않습니다(라이선스).

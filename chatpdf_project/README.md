# 📄 ChatPDF

PDF를 업로드하면 문서 내용을 바탕으로 질문에 답해 주는 **RAG(Retrieval-Augmented Generation) 기반 챗봇**입니다.

LLM이 일반 지식으로 답을 지어내지 않도록, 업로드한 문서에서 질문과 관련된 부분을 먼저 찾아 그 내용만 근거로 답변합니다. 문서에 없는 내용을 물으면 "문서에서 확인되지 않습니다"라고 답합니다.

## 주요 기능

- **PDF 업로드:** 사이드바에서 PDF를 올리면 자동으로 분석합니다.
- **문서 기반 질의응답:** 답변에 쓸 문서 내용을 페이지 번호와 함께 LLM에 전달합니다.
- **대화 맥락 유지:** 이전 질문과 답변을 기억해서 이어지는 질문에도 답합니다.
- **스트리밍 응답:** 답변이 생성되는 대로 화면에 바로 표시됩니다.
- **벡터 DB 재사용:** 한 번 분석한 PDF는 저장해 두고, 같은 파일을 다시 올리면 임베딩을 다시 하지 않습니다.
- **장애 대응:** 메인 모델이 붐비거나(503) 사용량 제한(429)에 걸리면 예비 모델로 자동 전환합니다. 둘 다 실패하면 이해하기 쉬운 안내 문구를 보여 줍니다.

## 기술 스택

| 구분 | 사용 기술 |
|---|---|
| UI | Streamlit |
| RAG 프레임워크 | LangChain (LCEL) |
| LLM | Google Gemini (`gemini-3.5-flash`, 예비: `gemini-3.5-flash-lite`) |
| 임베딩 | Google Gemini (`gemini-embedding-2-preview`) |
| 벡터 DB | Chroma |
| PDF 처리 | PyPDF (`PyPDFLoader`) |

## 동작 원리

```
[PDF 업로드]
     │
     ▼
1. 로드      PyPDFLoader로 페이지별 텍스트 추출
     │
     ▼
2. 분할      RecursiveCharacterTextSplitter로 500자 청크로 나누기 (50자 겹침)
     │
     ▼
3. 저장      Gemini 임베딩으로 벡터화 → Chroma DB에 저장
     │
     ▼
[사용자 질문]
     │
     ▼
4. 검색      질문과 가장 비슷한 청크 3개 찾기
     │
     ▼
5. 생성      [검색된 문서 + 대화 기록 + 질문]을 프롬프트로 만들어 Gemini에 전달
     │
     ▼
[답변 출력]
```

## 프로젝트 구조

```
chatpdf_project/
├── app.py             # Streamlit 앱 (RAG 파이프라인 + 채팅 UI)
├── requirements.txt   # 필요한 패키지 목록
├── .env               # API 키 (직접 만들기, git에 올리지 않음)
├── .gitignore
└── vector_db/         # 실행 시 자동 생성되는 벡터 DB (git에 올리지 않음)
```

## 실행 방법

### 1. 패키지 설치

Python 3.10 이상이 필요합니다. Python 3.14에서 테스트했습니다.

```bash
pip install -r requirements.txt
```

### 2. API 키 설정

[Google AI Studio](https://aistudio.google.com)에서 API 키를 발급받은 뒤, `chatpdf_project` 폴더에 `.env` 파일을 만들고 아래처럼 적습니다.

```
GOOGLE_API_KEY=발급받은_키
```

### 3. 실행

```bash
cd chatpdf_project
python -m streamlit run app.py
```

브라우저가 열리면 왼쪽 사이드바에서 PDF를 업로드하고 아래 입력창에 질문하면 됩니다.

> Windows에서 `streamlit` 명령어를 찾을 수 없다는 에러가 나면, 위처럼 `python -m streamlit`으로 실행하세요.

## 설정 변경

사용할 모델은 `app.py` 위쪽에서 바꿀 수 있습니다.

```python
CHAT_MODEL = 'gemini-3.5-flash'
FALLBACK_CHAT_MODEL = 'gemini-3.5-flash-lite'
EMBEDDING_MODEL = 'gemini-embedding-2-preview'
```

- 청크 크기와 겹침: `get_vectorstore()`의 `chunk_size`, `chunk_overlap`
- 검색할 청크 개수: `build_rag_chain()`의 `search_kwargs={'k': 3}`

임베딩 모델을 바꾸면 기존 벡터와 호환되지 않습니다. 그래서 벡터 DB는 `vector_db/<임베딩 모델 이름>/<PDF 해시값>` 폴더에 모델별로 따로 저장됩니다.

## 참고 및 한계

- **무료 등급 사용량 제한:** Gemini API 무료 등급은 분당 요청 수 제한이 있습니다. 질문을 연속으로 빠르게 하면 제한에 걸릴 수 있고, 1분쯤 지나면 풀립니다.
- **데이터 사용:** 무료 등급에서는 입력한 내용이 Google의 서비스 개선에 사용될 수 있습니다. 민감한 문서는 업로드하지 마세요.
- **스캔한 PDF는 지원하지 않습니다:** 이미지로만 된 PDF는 텍스트를 추출할 수 없습니다(OCR 미지원).
- **후속 질문 검색:** 대화 기록은 답변 생성에는 쓰이지만 문서 검색에는 쓰이지 않습니다. "그럼 그건?"처럼 앞 질문에 기대는 짧은 질문은 관련 없는 부분을 찾아올 수 있습니다.

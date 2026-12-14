import os
import hashlib
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

# 사용할 Gemini 모델 (모델을 찾을 수 없다는 에러가 나면 여기만 바꾸면 됨)
CHAT_MODEL = 'gemini-3.5-flash'
FALLBACK_CHAT_MODEL = 'gemini-3.5-flash-lite'  # 메인 모델이 붐비거나(503) 제한(429)일 때 사용
EMBEDDING_MODEL = 'gemini-embedding-2-preview'


def friendly_error(e: Exception) -> str:
    """API 에러를 사용자가 이해할 수 있는 안내 문구로 바꿉니다."""
    msg = str(e)
    if '503' in msg or 'UNAVAILABLE' in msg:
        return '지금 Gemini 서버가 붐빕니다. 잠시 후 다시 시도해 주세요.'
    if '429' in msg or 'RESOURCE_EXHAUSTED' in msg:
        return '무료 사용량 제한에 걸렸습니다. 1분 정도 기다린 뒤 다시 시도해 주세요.'
    if '404' in msg or 'NOT_FOUND' in msg:
        return '모델을 찾을 수 없습니다. app.py 위쪽의 모델 이름을 확인해 주세요.'
    if 'API key' in msg or 'API_KEY' in msg or '401' in msg or '403' in msg:
        return 'API 키가 올바르지 않습니다. .env 파일의 GOOGLE_API_KEY를 확인해 주세요.'
    return f'오류가 발생했습니다: {msg[:200]}'

st.title("📄 ChatPDF")

if not os.getenv('GOOGLE_API_KEY'):
    st.error('GOOGLE_API_KEY를 .env 파일에 설정해주세요. (형식: GOOGLE_API_KEY=발급받은_키)')
    st.stop()


# 1~3단계: PDF 로드 → 청크 분할 → 벡터 DB 저장
# Streamlit은 입력할 때마다 파일 전체를 재실행하므로, 캐시로 같은 PDF는 한 번만 처리
@st.cache_resource(show_spinner="PDF 분석 중...")
def get_vectorstore(file_bytes: bytes):
    file_id = hashlib.md5(file_bytes).hexdigest()  # PDF마다 고유한 폴더 이름
    # 임베딩 모델이 바뀌면 벡터가 호환되지 않으므로 모델 이름도 폴더 이름에 포함
    persist_dir = f"./vector_db/{EMBEDDING_MODEL}/{file_id}"
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

    # 이미 만든 DB에 벡터가 있으면 불러오기 (중복 저장 방지)
    # 폴더 존재 여부가 아니라 개수로 확인: 임베딩 도중 실패하면 빈 DB 폴더가 남기 때문
    if os.path.exists(persist_dir):
        existing = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
        if existing._collection.count() > 0:
            return existing

    # PyPDFLoader는 파일 경로가 필요하므로 업로드한 파일을 임시 파일로 저장
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(file_bytes)
        tmp_path = f.name
    try:
        pages = PyPDFLoader(tmp_path).load()  # 각 페이지가 하나의 Document 객체
    finally:
        os.remove(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,      # 한 청크의 크기 (500글자)
        chunk_overlap=50,    # 청크 간 겹침 (검색 정확도 향상)
    )
    chunks = splitter.split_documents(pages)

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
    )


# 4단계: RAG 체인 구성
def build_rag_chain(vectorstore):
    # 1. Retriever: 질문과 유사한 청크 top-3 검색
    retriever = vectorstore.as_retriever(search_kwargs={'k': 3})

    # 2. LLM: Gemini
    # thinking_level='low': 답하기 전 "생각" 단계를 줄여서 응답 속도 향상
    # max_retries=1: 기본값(6회)은 서버가 붐빌 때 오래 멈추므로, 빨리 포기하고 예비 모델로 넘어감
    main_llm = ChatGoogleGenerativeAI(
        model=CHAT_MODEL, temperature=0, thinking_level='low', max_retries=1,
    )
    fallback_llm = ChatGoogleGenerativeAI(
        model=FALLBACK_CHAT_MODEL, temperature=0, thinking_level='low', max_retries=2,
    )
    llm = main_llm.with_fallbacks([fallback_llm])  # 메인 모델 실패 시 예비 모델로 자동 전환

    # 3. 프롬프트: 시스템 메시지 + 대화 기록 + 질문
    prompt = ChatPromptTemplate.from_messages([
        ('system',
         '당신은 PDF 문서 분석 전문가입니다.\n'
         '아래 문서 내용을 바탕으로만 질문에 답하세요.\n'
         '문서에 없는 내용은 "문서에서 확인되지 않습니다"라고 답하세요.\n\n'
         '[문서 내용]\n{context}'),

        MessagesPlaceholder(variable_name='chat_history'),  # 이전 대화 기록
        ('human', '{question}'),  # 현재 질문
    ])

    # 4. 문서 포매터
    def format_docs(docs):
        return '\n\n'.join(
            f'[페이지 {doc.metadata.get("page", i)+1}] {doc.page_content}'
            for i, doc in enumerate(docs)
        )

    # 5. 체인 구성 (LCEL)
    chain = (
        {
            'context': (lambda x: x['question']) | retriever | format_docs,
            'question': lambda x: x['question'],
            'chat_history': lambda x: x.get('chat_history', []),
        }
        | prompt | llm | StrOutputParser()
    )

    return chain


# 사이드바: PDF 업로드
with st.sidebar:
    uploaded = st.file_uploader("PDF 선택", type="pdf")

if not uploaded:
    st.info("왼쪽에서 PDF를 업로드하세요.")
    st.stop()

try:
    vectorstore = get_vectorstore(uploaded.getvalue())
except Exception as e:
    st.error(f'PDF 분석 실패: {friendly_error(e)}')
    st.stop()

chain = build_rag_chain(vectorstore)

# 대화 기록 (Streamlit은 매번 재실행되므로 session_state에 저장)
if "messages" not in st.session_state or st.session_state.get("file") != uploaded.name:
    st.session_state.messages = []  # PDF가 바뀌면 대화 초기화
    st.session_state.file = uploaded.name

# 이전 대화 표시
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)


def process_question(question: str):
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        try:
            # 스트리밍: 답변이 생성되는 대로 글자가 바로 화면에 표시됨
            stream = chain.stream({
                'question': question,
                'chat_history': st.session_state.messages,
            })
            answer = st.write_stream(stream)
        except Exception as e:
            st.error(friendly_error(e))
            return  # 실패한 질문은 대화 기록에 남기지 않음

    # 대화 기록에 추가
    st.session_state.messages.append(HumanMessage(content=question))
    st.session_state.messages.append(AIMessage(content=answer))


# 입력창
if user_input := st.chat_input("질문하세요..."):
    process_question(user_input)

"""
문서분할, 임베딩, 벡터스토어를 만드는 로직을 작성해놓는 모듈을 저장할거임
"""
import json
from pathlib import Path
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_openai import OpenAIEmbeddings


# 현재 경로를 가져오자
# ohgi_data.py의 파일 위치 - 프로젝트 루트를 의미한다.
#.parent 상위폴더 접근 가능
ROOT = Path(__file__).resolve().parent.parent


#규정집 데이터가 위치한 경로
DATA = ROOT / "data"

#Chroma 벡터 데이터베이스 파일이 영구 저장된 경로
CHROMA_DIR = ROOT / "chroma_db"

#임베딩 및 유사도 검색에 쓰일 임베딩모델
EMBEDDING_MODEL = "text-embedding-3-large"

#메뉴 목록 읽어오는 함수
def load_menus() -> list[dict]:
    with open(DATA/"menus.json", encoding="utf-8") as f:
        return json.load(f)

#Document Loader & Splitter 함수
def load_articles() -> list[Document]:
    # 1. ## 장 제목(chapter)과 ### 조 제목(article)을 기준으로 텍스트를 분할하는 분할기 생성
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("##", "chapter"),
            ("###", "article")
        ]
    )

    # 2. 1에서 만든 마크다운 규정집을 읽어서 분할된 Document 목록 생성
    markdown_text = (DATA / "ohgi_regulations.md").read_text(encoding="utf-8")
    articles = header_splitter.split_text(markdown_text)

    # 3. 머리말(첫페이지 제목)을 제외하고 35개 조문의 Document List 구성
    #필요없는 내용 제거
    articles_on_title = [s for s in articles if "article" in s.metadata]

    # [조건] -> 임베딩 시 조문 제목이 함께 반영되도록 page_content 앞에 조문 제목을 붙여주세요
    # 메타데이터
    # source : "ohgi_regulations.md",
    # chapter, 제3장 취소와 환불
    # article, 예시 제13조 (환불 처리 기간)
    # article_no : 예시 -> 제13조
    # 조항 제목도 검색에 반영되도록 본문 맨 앞에 붙인다.
    for a in articles_on_title:
        a.metadata["source"] = "ohgi_regulations.md"
        a.metadata["article_no"] = a.metadata["article"].split(" ")[0]
        a.page_content = f"{a.metadata['article']}\n{a.page_content}"

    return articles_on_title

#VectorStore 반환하는 함수
def get_vectorstore() -> Chroma:
    vectorstore = Chroma(
        collection_name="ohgi_regulations",
        embedding_function=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=str(CHROMA_DIR)

    )
    # 임베딩해서 문서를 넣을텐데
    # 문서 ID를 기준으로 지정된 데이터가 있으면 저장하지 않게 하기
    if not vectorstore.get(limit=1)["ids"]:
        # articles 읽어오기
        articles = load_articles()

        # article_no를 고유한 id값으로 해서 articles를 임베딩하고 영구 저장한다.
        vectorstore.add_documents(articles, ids=[a.metadata["article_no"] for a in articles])
    return vectorstore

from dotenv import load_dotenv

load_dotenv()

# test_vectorstore = get_vectorstore()
# print(test_vectorstore.get(ids=["제13조"]))
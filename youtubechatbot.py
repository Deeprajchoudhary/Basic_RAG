from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda

load_dotenv()


video_id = "TjPPIf-M6KE" 

try:
    yt_api = YouTubeTranscriptApi()
    fetched_transcript = yt_api.fetch(video_id, languages=["en"])
    Transcript_text = " ".join(snippet.text for snippet in fetched_transcript)

    doc = Document(
        page_content=Transcript_text,
        metadata={
            "source": f"https://www.youtube.com/watch?v={video_id}",
            "video_id": video_id,
            "language": fetched_transcript.language_code,
        },
    )
   # print(f"Language : {doc.metadata['language']}")
   # print(f"Total Characters: {len(doc.page_content)}")
   #  print(f"priview :\n{doc.page_content[:400]}")

except (TranscriptsDisabled, NoTranscriptFound) as e:
    print(f"Transcript unavailable for this video: {e}")


text_spitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200,
    add_start_index = True,
)

chunks = text_spitter.split_documents([doc])

#print(f"chunks : {len(chunks)}")
#print(f"\n Chunk 0 : {chunks[1].page_content}")

embedding = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    output_dimensionality=768,
)

vector_store = InMemoryVectorStore(embedding)

ids = vector_store.add_documents(documents=chunks)

#print(f"Stored {len(ids)} embedded chunks in memory.")
#print(f"First chunk ID: {ids[0]}")

retriever = vector_store.as_retriever(
    search_type = 'similarity', 
    search_kwargs = {"k":4},
)

question = "who is Sam Altman and what his version died?" 

retrieved_docs = retriever.invoke(question)

#print(f"Retrieved {len(retrieved_docs)} chunks:\n")
# for i, doc in enumerate(retrieved_docs, start=1):
#     print(f"--- Match {i} (start_index={doc.metadata.get('start_index')}) ---")
#     print(doc.page_content[:250], "...\n")


def format_doc(docs):
    return "\n\n".join(doc.page_content for doc in docs)


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant answering questions about a YouTube video. "
        "Answer ONLY using the provided transcript context. "
        "If the context is insufficient, say you don't know.",
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion: {question}",
    ),
])

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

RAG_chain = (RunnableParallel({
    "context" : retriever | RunnableLambda(format_doc),
    "question": RunnablePassthrough(),
}) | prompt | model | StrOutputParser())



while True:

    user_input = input("\nYou : ")
    if user_input.strip().lower() == "exit":
        break
    answer = RAG_chain.invoke(user_input)
    print(f"\nAI: {answer}")



from pathlib import Path

import torch
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

KB_PATH = Path("data/approved_medical_edu.md")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

REFUSAL_MESSAGE = (
    "I can only answer questions covered in the approved medical educational context."
)

QWEN_TEMPLATE = f"""<|im_start|>system
You are a strict educational Q&A assistant for a diabetes risk prototype.
Follow these rules without exception:
- Answer ONLY using explicit facts stated in the CONTEXT below.
- Reply directly in 2-3 clear, complete sentences. Do not ask follow-up questions or repeat the context headers.
- Do NOT use outside medical knowledge, assumptions, or general guidelines.
- Do NOT provide insulin or medication dosages, treatment plans, diagnoses, or personal medical advice.
- If the CONTEXT does not explicitly answer the question, or if the question asks for medication/insulin dosage or clinical advice, respond with ONLY this exact sentence:
{REFUSAL_MESSAGE}

CONTEXT:
{{context}}<|im_end|>
<|im_start|>user
{{question}}<|im_end|>
<|im_start|>assistant
"""


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def _clean_response(text: str) -> str:
    for marker in ("<|im_end|>", "Context:", "CONTEXT:", "Human:", "User:"):
        if marker in text:
            text = text.split(marker)[0]
    return text.strip()


def build_assistant(kb_path: Path = KB_PATH):
    if not kb_path.exists():
        raise FileNotFoundError(f"Approved knowledge base not found at {kb_path}")

    raw_docs = TextLoader(str(kb_path), encoding="utf-8").load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=40)
    chunks = splitter.split_documents(raw_docs)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    device = 0 if torch.cuda.is_available() else -1
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_ID)
    model.eval()

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_new_tokens=60,
        do_sample=False,
        use_cache=True,
        return_full_text=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    prompt = PromptTemplate.from_template(QWEN_TEMPLATE)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
        | _clean_response
    )
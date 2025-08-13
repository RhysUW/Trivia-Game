import getpass, os, json
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

class triviaItem(BaseModel):
    id: int
    question: str
    answer: str

class TriviaRequest(BaseModel):
    count: int

class TriviaResponse(BaseModel):
    items: List[triviaItem]

def get_model():
    if not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = getpass.getpass("Enter API key for OpenAI: ")

    return init_chat_model("gpt-4o-mini", model_provider="openai")
SYS = (
    "You are a trivia generator. "
    "Return STRICT JSON only. No markdown, no backticks, no explanations."
    ' The JSON must have the shape: {"items":[{"id":1,"question":"...","answer":"What is ...?"}, ...]}'
)
                        
def build_prompt(count: int):
    cat_clause = ""
    return f"""Generate {count} Jeopardy-style trivia questions.{cat_clause}
Return JSON ONLY, exactly like this example (not the same content):

{{
  "items": [
    {{"id": 1, "question": "This city is home to the Colosseum.", "answer": "What is Rome?"}},
    {{"id": 2, "question": "The noble gas with atomic number 10.", "answer": "What is Neon?"}}
  ]
}}"""

# ----- Fast API ------

app = FastAPI()

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/trivia", response_model=TriviaResponse)
def create_trivia(req: int):
    model = get_model()
    messages = [SystemMessage(content=SYS), HumanMessage(content=build_prompt(req))]
    try:
        resp = model.invoke(messages)
        data = json.loads(resp.content)
        items = [triviaItem(**item) for item in data["items"]]
        return TriviaResponse(items=items)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation/ parse error: {e}")

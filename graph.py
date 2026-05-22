import sys
import os
from dotenv import load_dotenv

print("[CHECKPOINT 1] Démarrage du script")
load_dotenv()

print("[CHECKPOINT 2] Importation des modules")
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS  
from langchain_core.tools import create_retriever_tool, tool
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

print("[CHECKPOINT 3] Initialisation du LLM et des Embeddings")
# Assurez-vous d'avoir votre clé OPENAI_API_KEY dans le fichier .env
llm = ChatOpenAI(model="gpt-4o", temperature=0)
embeddings = OpenAIEmbeddings()

texts = [
    "Je m'appelle Niema, je suis professeur.",
    "Je travaille à Oracle.",
    "J'ai un diplôme en ingénierie.",
    "Mes compétences incluent le Machine Learning et LangGraph."
]

print("[CHECKPOINT 4] Création du VectorStore FAISS")
vectorstore = FAISS.from_texts(
    texts=texts,
    embedding=embeddings
)

print("[CHECKPOINT 5] Configuration du Retriever et des Tools")
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

retriever_tool = create_retriever_tool(
    retriever=retriever,
    name="CV_search",
    description="Search information about employee CVs and biographies."
)

@tool
def send_mail(subject: str, content: str, address: str) -> str:
    """Send an email with the specified subject and content."""
    print("\n========== EMAIL ==========")
    print(f"To      : {address}")
    print(f"Subject : {subject}")
    print(f"Content : {content}")
    print("===========================\n")
    return "Mail envoyé avec succès."

@tool
def get_employe_info(name: str) -> str:
    """Get employee salary and seniority information."""
    if name.lower() == "niema":
        return "Salaire: 120000 dirhams | Seniority: 5 ans."
    return "Employé non trouvé."

tools = [retriever_tool, send_mail, get_employe_info]

print("[CHECKPOINT 6] Création de l'Agent React LangGraph")
graph = create_agent(
    model=llm, 
    tools=tools,
    prompt="Answer the user question using provided tools" 
)

if __name__ == "__main__":
    print("[CHECKPOINT 7] Préparation de la requête")
    query = """
    Je veux le nom, les diplômes et le salaire de Yassine,
    puis envoyer un email à test@gmail.com avec un résumé de ces informations.
    """
    
    print("[CHECKPOINT 8] Lancement de l'agent (Invoke)...")
    resp = graph.invoke({
        "messages": [HumanMessage(content=query)]
    })

    print("\n================ RESULT ================\n")
    print(resp["messages"][-1].content)
        
    print("\n[CHECKPOINT 9] Fin du script avec succès ! 🚀")
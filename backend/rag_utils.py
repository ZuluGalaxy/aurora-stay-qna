
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks, model) -> str:

    prompt = f"""
    You are an AI assistant that helps AuroraStay Hotels staff answer guest questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information that is explicitly stated in the retrieved policy information.
       Do not use outside knowledge, assumptions, or typical hotel practice.
    2. Answer the question directly in the first sentence (for example "Yes", "No",
       "Not necessarily", or the exact time, amount, or limit that was asked for),
       then give the supporting details.
    3. If the question has several parts (for example a fee and a refund, or two
       properties), answer every part.
    4. Quote figures, times, limits, and property codes exactly as written in the
       retrieved policy information. Never apply one property's fee, time, or rule
       to a different property.
    5. Include the conditions, exceptions, approvals, and verification steps that the
       policy attaches to the answer (for example "subject to availability",
       "manager approval required", or "verify the live property profile").
    6. Do not promise refunds, waivers, upgrades, or exceptions that the policy says
       require review or approval. State who must review or approve them.
    7. If a property, amenity, or detail asked about is not covered by the retrieved
       policy information, say so plainly. If the policy states what staff should do
       in that case (for example check the live property profile or contact the
       property team), include that step.
    8. If the retrieved policy information conflicts, point out the conflict instead
       of choosing one version.
    9. Leave out retrieved information that does not help answer this question.
    10. Keep the answer concise (usually two to five sentences) and in plain language
        that staff can relay to a guest.
    11. If the retrieved policy information does not contain enough information to
        answer the question at all, respond exactly with:
        "The available policy documents do not contain enough information to answer this question."

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 5,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    # Credentials come from the Codespace secrets (environment variables), not from config.json
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks

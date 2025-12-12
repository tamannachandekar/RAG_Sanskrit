from gpt4all import GPT4All

def load_llm(model_name="mistral-7b-instruct.gguf"):
    llm = GPT4All(model_name)
    return llm

def generate_answer(context, query, llm):
    prompt = f"""
    Context: {context}
    Question: {query}
    Answer in simple Sanskrit: 
    """

    response = llm.generate(prompt, max_tokens=200)
    return response

if __name__ == "__main__":
    llm = load_llm()
    print(generate_answer("अयं आत्मा ब्रह्म", "आत्मा का अर्थ?", llm))




# from transformers import pipeline
# from retrieve import retrieve_documents

# def generate_response(query, model_name='gpt2'):
#     """Generate response using retrieved documents and a language model."""
#     docs = retrieve_documents(query)
#     context = "\n".join([doc.page_content for doc in docs])
#     prompt = f"Context: {context}\n\nQuestion: {query}\n\nAnswer:"
#     generator = pipeline('text-generation', model=model_name)
#     response = generator(prompt, max_length=200, num_return_sequences=1)[0]['generated_text']
#     return response

# if __name__ == "__main__":
#     query = "Explain Sanskrit grammar."
#     response = generate_response(query)
#     print(f"Response: {response}")

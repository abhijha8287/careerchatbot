import streamlit as st
from langchain_helper import PROVIDERS, create_vector_db, get_qa_chain 
st.title('Career Guidance 👨🏻‍🏫')

provider=st.sidebar.radio("Provider", list(PROVIDERS))
user_key=st.sidebar.text_input(f"{provider} API key (optional)", type="password", help="Leave blank to use the app's own key, if it has one.")

btn=st.button("Create Knowledgebase")

if btn:
    pass
question=st.text_input("Ask a question")
if question:
    api_key=user_key.strip() or st.secrets.get(PROVIDERS[provider]["secret"])
    if not api_key:
        st.warning(f"Enter a {provider} API key in the sidebar.")
        st.stop()
    chain=get_qa_chain(provider, api_key)
    response=chain.invoke(question)
    st.header('Answer: ')
    st.write(response['result'])
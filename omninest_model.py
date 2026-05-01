import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- CONFIGURATION ---
st.set_page_config(page_title="OmniNest: CTG Real Estate", layout="wide")

# load the models
@st.cache_resource
def loaddata():
    df = joblib.load('df_ctg.joblib')
    similarity = joblib.load('hybrid_similarity.joblib')
    model = joblib.load('price_model.joblib')
    le_area = joblib.load('encoded_area.joblib')
    le_cat = joblib.load('encoded_category.joblib')
    return df, similarity, model, le_area, le_cat

df, similarity, model, le_area, le_cat = loaddata()



#header
st.title("OmniNest : Find Your Nest Anywhere")
st.markdown("Predict prices and find properties in Chattogram.")

tab1, tab2= st.tabs(["Price Predictor","Property Recommender"])

##with tab1:
#SIDEBAR: PRICE PREDICTOR ---

with tab1:
    

    col1,col2=st.columns(2)

    with col1:
        area=st.selectbox("Select Area", sorted(le_area.classes_))
        category=st.selectbox("Property Category", sorted(le_cat.classes_))
        sqft = st.number_input("Floor Area (sqft)", min_value=100, max_value=20000, value=1200)

    with col2:
        beds = st.number_input("Bedrooms", min_value=0, max_value=10, value=3)
        baths = st.number_input("Bathrooms", min_value=0, max_value=10, value=3)


    if st.button("Calculate Estimated Price"):
        area_enc = le_area.transform([area])[0]
        cat_enc = le_cat.transform([category])[0]

        features = np.array([[sqft, beds, baths, area_enc, cat_enc]])
        prediction = model.predict(features)[0]
        
        st.success(f"Estimated Price:{prediction:,.2f}")

##with tab2:
##RECOMMENDATION SYSTEM ---
with tab2:
    st.subheader("Find Your Desired Properties")

    cola,colb=st.columns(2)

    with cola:
        user_cat = st.selectbox("What type of property?", sorted(df['category'].unique()))

    with colb:
        user_area = st.selectbox("Preferred Location", sorted(df['area_zone'].unique()))

    if st.button("FIND NESTS"):

        indx= df[(df['category']==user_cat) & (df['area_zone'] == user_area)]

        if indx.empty:
           st.warning(f"No {user_cat} properties found in {user_area}. Showing top results for {user_cat} across Chattogram instead:")
           display_df = df[df['category'] == user_cat].head(20)
        else:
            display_df = indx.head(20)

         # Display results
        if not display_df.empty:
            for index, row in display_df.iterrows():
                with st.expander(f" {row['title']}"):
                    c1, c2 = st.columns([1, 2])
                    with c1:
                        st.metric("Price", f"{row['price_value']:,.0f} BDT")
                        st.write(f"{row['floor_area_sqft']} sqft")
                    with c2:
                        st.write(f"**Location:** {row['area_zone']}")
                        st.write(f"**Details:** {row['tags'][:150]}...")
                        st.write(f"**Type:** {row['category']} | {row['bedrooms']} Beds")
                        st.write(f"**Address:** {row['address']}")
        else:
                        st.error("No properties found for this category anywhere in the dataset.")


##ADD A LLM MODEL(ChatBot) TO HELP THE USER 
import google.generativeai as genai

genai.configure(api_key="AIzaSyD2UGExW-q4NUn1_aghLH0xriraRp04IuY")
##model_ai = genai.GenerativeModel('models/gemini-1.5-flash-latest')
# Change your model setup to the 2026 stable preview name
model_ai = genai.GenerativeModel('gemini-3-flash-preview')

##add this chatbot in sidebar
with st.sidebar:
     st.header("OmniNest AI Assistant")
     st.info("Ask me about Chattogram areas, living costs, or real estate terms!")


     user_ques=st.text_input("How can I help you today?")

     if user_ques:
          with st.spinner("Thinking..."):
                try:
                    
                    prompt = (
                        f"You are OmniNest AI. The user is asking about {user_ques}. "
                        "You do not have the live database, but the app has a 'Price Predictor' tab. "
                        "If they ask for prices, tell them to check the Price Predictor tab for Agrabad, "
                        "but mention that Agrabad is a prime commercial and residential hub in Chattogram."
                              )
                    
                    response=model_ai.generate_content(prompt)

                    st.write("-----")
                    st.write(response.text)

                except Exception as e:
                    st.error(f"Error : {e}")
                         
                    





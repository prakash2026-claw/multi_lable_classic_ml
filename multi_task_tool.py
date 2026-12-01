import pandas as pd
from pycaret.classification import load_model as load_model_cls, predict_model as predict_model_cls
from pycaret.regression import load_model as load_model_rgr, predict_model as predict_model_rgr
import streamlit as st
import streamlit.components.v1 as components

# Set page configurations
st.set_page_config(page_title="Multi-Task Tool Predictor", layout="wide")

# 1. Load the trained PyCaret model (cached so it only loads once)
@st.cache_resource
def get_model_cls(m_name):
    # Make sure model is in the same directory as this script
    # multi_task_tool
    return load_model_cls(m_name)

model_island = get_model_cls("multi_task_tool_model_island")
model_tooltype = get_model_cls("multi_task_tool_model_tooltype")


@st.cache_resource
def get_model_rgr(m_name):
    # Make sure model is in the same directory as this script
    # multi_task_tool
    return load_model_rgr(m_name)
    
model_price = get_model_rgr("multi_task_tool_model_price")    

st.title("🏥 Multi-Task Tool Prediction Dashboard")
#st.link_button("Go to kaggle completion page", "https://www.kaggle.com/competitions/prediksi-biaya-operasional-cabang-odp-b-2-2026")
st.write("Visit [Kaggle competition page](https://www.kaggle.com/competitions/multi-task-tool-prediction) for more details.")

multi_task_tool_sample_train = pd.read_csv("multi_task_tool_sample_train.csv")
multi_task_tool_sample_test = pd.read_csv("multi_task_tool_sample_test.csv")




with st.expander("View Sample Train Data. Class Lables: Island,ToolType; Regression Label: Price"):
    st.info("chose rows from below selection box to test model")
    st.dataframe(multi_task_tool_sample_train, hide_index=True, use_container_width=True)

with st.expander("View Sample Unseen Data"):
    st.info("chose rows from below selection box to test model")
    st.dataframe(multi_task_tool_sample_test, hide_index=True, use_container_width=True)

# st.write("Fill out the client realted details below to check the Multi-Task Tool prediction.")


# 1. Let user choose between Train or Test sample
dataset_choice = st.radio("Choose dataset:", ["Train", "Test"], horizontal=True)
sample_df = multi_task_tool_sample_train if dataset_choice == "Train" else multi_task_tool_sample_test

# sample_df = elec_gen_sample_train  #for only train case. for both cases see above.

# 2. Let the user pick a row index
selected_idx = st.selectbox("Select a row to predict:", sample_df.index)
selected_row = sample_df.loc[selected_idx]

left_col, right_col = st.columns([2, 1])

with left_col:
    # 1. Reserve a spot ABOVE the form
    result_box = st.empty()

with right_col:
    # 3. Dynamically build the form with all columns from that row
    with st.form("prediction_form"):
    
        # Submit button for the form
        submit_button = st.form_submit_button(label="🚀 Predict",type="primary")
        st.write("Selected data is ...",dataset_choice,", row is...",selected_idx)
        
        user_inputs = {}
        
        for col in sample_df.columns:
            val = selected_row[col]
            is_null = pd.isna(val)
            
            if pd.api.types.is_integer_dtype(sample_df[col]):
                user_inputs[col] = st.number_input(col, value=None if is_null else int(val), step=1)
            elif pd.api.types.is_float_dtype(sample_df[col]):
                user_inputs[col] = st.number_input(col, value=None if is_null else float(val), step=0.01)
            else:
                user_inputs[col] = st.text_input(col, value="" if is_null else str(val)) 
    
        # # Submit button for the form  #this button moved to top of form.
        # submit_button = st.form_submit_button("Predict")

# 3. Handle Prediction Logic upon form submission
if submit_button:
    # Compile the form inputs into a dictionary matching your PyCaret model's features
    # input_data = {'Gender': Gender,'Driving_License': Driving_License,'Region_Code': Region_Code,'Previously_Insured': Previously_Insured,'Vehicle_Age': Vehicle_Age,'Vehicle_Damage': Vehicle_Damage,'Policy_Sales_Channel': Policy_Sales_Channel,'Vintage': Vintage,'Age': Age,'Annual_Premium': Annual_Premium}    
    
    # Convert input dict to DataFrame
    df = pd.DataFrame([user_inputs])
    
    # with st.spinner("Calculating risk..."):
    with result_box.container():
        # Make the prediction using PyCaret
        predictions_island = predict_model_cls(model_island, data=df,round=2)
        predictions_tooltype = predict_model_cls(model_tooltype, data=df,round=2)
        predictions_price = predict_model_rgr(model_price, data=df,round=2)
        # predictions = predict_model(model, data=df,round=2)
        prediction_label_island = predictions_island["prediction_label"].iloc[0]
        prediction_label_tooltype = predictions_tooltype["prediction_label"].iloc[0]
        prediction_label_price = predictions_price["prediction_label"].iloc[0]
        
        # prediction_score_1 = predictions["prediction_score_1"].iloc[0]
        # prediction_score_0 = predictions["prediction_score_0"].iloc[0]
        
        # Display the result to the user
        st.success("### Prediction Complete!")
        # st.metric(label="Multi-Task Tool Result", value=f"Island: {prediction_label_island}, ToolType: {prediction_label_tooltype}, Price: {prediction_label_price}")
        st.info(label="Multi-Task Tool Results")
        st.metric(label="Island", value=prediction_label_island)
        st.metric(label="ToolType", value=prediction_label_tooltype)
        st.metric(label="Price", value=prediction_label_price)
        
        # st.metric(label="Risk Status Result", value=f"Class: {prediction_label}")
        # st.metric(label="Prediction Confidence Scores", value=f"Class 0 Score:{prediction_score_0}, Class 1 Score:{prediction_score_1}")
        st.info("Few useful plots for Island label:")
        st.image("multi_task_tool_feature_island.png")
        st.image("multi_task_tool_error_island.png")
        # st.image("multi_task_tool_class_reprot_island.png")
        
        st.info("Few useful plots for TooType label:")
        st.image("multi_task_tool_feature_tooltype.png")
        st.image("multi_task_tool_error_tooltype.png")
        # st.image("multi_task_tool_class_reprot_tooltype.png")
        
        st.info("Few useful plots for Price label:")
        st.image("multi_task_tool_feature_price.png")
        st.image("multi_task_tool_error_price.png")
        st.image("multi_task_tool_residuals_price.png")
        

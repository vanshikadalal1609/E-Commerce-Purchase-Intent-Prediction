from pathlib import Path
import sys
import streamlit as st
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from src.data import load_dataset,TARGET,FEATURE_COLUMNS
from src.modeling import train_models,load_artifacts,predict_session,ARTIFACT_DIR

st.set_page_config(page_title="Purchase Intent Intelligence",page_icon="🛍️",layout="wide")
st.title("🛍️ E-Commerce Purchase Intent Intelligence")
st.caption("Machine-learning estimates of online shopping-session purchase likelihood.")

@st.cache_data(show_spinner=False)
def data(): return load_dataset()

@st.cache_resource(show_spinner=False)
def model_bundle():
    if not (ARTIFACT_DIR/"best_model.joblib").exists():
        with st.spinner("Training models for the first run..."): train_models()
    return load_artifacts()

try:
    df=data()
except Exception as exc:
    st.error("Dataset loading failed.")
    st.exception(exc)
    st.stop()

overview,predict,batch,evaluation=st.tabs(["Dataset insights","Predict a session","Batch scoring","Model evaluation"])
with st.sidebar:
    st.header("Project")
    st.write("UCI Online Shoppers Purchasing Intention")
    st.write("Target: Revenue")
    st.info("Predictions are estimates, not guarantees.")

with overview:
    a,b,c=st.columns(3)
    a.metric("Sessions",f"{len(df):,}")
    b.metric("Features",len(FEATURE_COLUMNS))
    c.metric("Purchase rate",f"{df[TARGET].mean()*100:.1f}%")
    st.dataframe(df.head(12),use_container_width=True)
    l,r=st.columns(2)
    l.subheader("Purchase outcomes")
    l.bar_chart(df[TARGET].value_counts().rename(index={False:"No purchase",True:"Purchase"}))
    r.subheader("Visitor types")
    r.bar_chart(df.VisitorType.value_counts())
    engage=df.groupby(TARGET)[["Administrative","Informational","ProductRelated"]].mean()
    engage.index=["No purchase" if not bool(x) else "Purchase" for x in engage.index]
    st.subheader("Average page counts by outcome")
    st.bar_chart(engage)

with predict:
    st.subheader("Individual session prediction")
    spec={"Administrative":(0.0,0.0,27.0),"Administrative_Duration":(0.0,0.0,5000.0),"Informational":(0.0,0.0,20.0),"Informational_Duration":(0.0,0.0,5000.0),"ProductRelated":(5.0,0.0,700.0),"ProductRelated_Duration":(120.0,0.0,10000.0),"BounceRates":(0.02,0.0,1.0),"ExitRates":(0.04,0.0,1.0),"PageValues":(0.0,0.0,500.0),"SpecialDay":(0.0,0.0,1.0),"OperatingSystems":(2.0,1.0,8.0),"Browser":(2.0,1.0,13.0),"Region":(1.0,1.0,9.0),"TrafficType":(2.0,1.0,20.0)}
    cols=st.columns(3); values={}
    for i,(k,(v,lo,hi)) in enumerate(spec.items()):
        with cols[i%3]: values[k]=st.number_input(k,min_value=lo,max_value=hi,value=v)
    values["Month"]=st.selectbox("Month",["Feb","Mar","May","June","Jul","Aug","Sep","Oct","Nov","Dec"])
    values["VisitorType"]=st.selectbox("Visitor type",["Returning_Visitor","New_Visitor","Other"])
    values["Weekend"]=st.selectbox("Weekend",[False,True])
    if st.button("Predict",type="primary"):
        output=predict_session(model_bundle()["model"],values)
        st.metric("Estimated purchase probability",f"{output['probability']*100:.1f}%")
        st.progress(output["probability"])
        st.success("Likely purchase session" if output["prediction"] else "Likely non-purchase session")

with batch:
    up=st.file_uploader("Upload CSV with the 17 model input columns",type=["csv"])
    if up:
        frame=pd.read_csv(up); missing=[c for c in FEATURE_COLUMNS if c not in frame.columns]
        if missing: st.error("Missing columns: "+", ".join(missing))
        else:
            mdl=model_bundle()["model"]; p=mdl.predict_proba(frame[FEATURE_COLUMNS])[:,1]
            out=frame.copy(); out["purchase_probability"]=p; out["predicted_purchase"]=p>=0.5
            st.dataframe(out,use_container_width=True)
            st.download_button("Download scored CSV",out.to_csv(index=False).encode(),"purchase_intent_predictions.csv","text/csv")

with evaluation:
    if st.button("Train / refresh models"):
        with st.spinner("Training four candidate models and evaluating..."): train_models()
        st.success("Training completed.")
    if (ARTIFACT_DIR/"model_comparison.csv").exists():
        m=model_bundle()
        st.dataframe(m["comparison"].style.format({k:"{:.3f}" for k in ["accuracy","precision","recall","f1","roc_auc","pr_auc"]}),use_container_width=True)
        st.caption("Permutation importance shows the change in hold-out PR-AUC when a feature is shuffled. It is predictive reliance, not causation.")
        st.bar_chart(m["importance"].set_index("feature")["importance_mean"])
        st.dataframe(pd.read_csv(ARTIFACT_DIR/"confusion_matrix.csv",index_col=0),use_container_width=True)
    else: st.info("Train models to generate measured metrics.")

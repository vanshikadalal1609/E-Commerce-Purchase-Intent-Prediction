from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, classification_report
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from src.data import load_dataset, FEATURE_COLUMNS, TARGET, NUMERIC_COLUMNS, CATEGORICAL_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"
SEED = 42

def build_preprocessor():
    num = Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())])
    cat = Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric",num,NUMERIC_COLUMNS),("categorical",cat,CATEGORICAL_COLUMNS)], sparse_threshold=0.0)

def model_candidates():
    return {
        "Logistic Regression":LogisticRegression(max_iter=2000,class_weight="balanced",random_state=SEED),
        "Random Forest":RandomForestClassifier(n_estimators=300,min_samples_leaf=2,class_weight="balanced_subsample",random_state=SEED,n_jobs=-1),
        "Extra Trees":ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,class_weight="balanced",random_state=SEED,n_jobs=-1),
        "Histogram Gradient Boosting":HistGradientBoostingClassifier(max_iter=160,learning_rate=0.08,l2_regularization=1.0,random_state=SEED)
    }

def train_models():
    ARTIFACT_DIR.mkdir(parents=True,exist_ok=True)
    df=load_dataset()
    X,y=df[FEATURE_COLUMNS],df[TARGET].astype(int)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
    scores=[]; fitted={}
    for name,estimator in model_candidates().items():
        pipe=Pipeline([("preprocessor",build_preprocessor()),("classifier",estimator)])
        pipe.fit(Xtr,ytr)
        prob=pipe.predict_proba(Xte)[:,1]
        pred=(prob>=0.5).astype(int)
        scores.append({"model":name,"accuracy":accuracy_score(yte,pred),"precision":precision_score(yte,pred,zero_division=0),"recall":recall_score(yte,pred,zero_division=0),"f1":f1_score(yte,pred,zero_division=0),"roc_auc":roc_auc_score(yte,prob),"pr_auc":average_precision_score(yte,prob)})
        fitted[name]=pipe
    comparison=pd.DataFrame(scores).sort_values(["pr_auc","f1"],ascending=False)
    best_name=comparison.iloc[0]["model"]; best=fitted[best_name]
    prob=best.predict_proba(Xte)[:,1]; pred=(prob>=0.5).astype(int)
    imp=permutation_importance(best,Xte,yte,scoring="average_precision",n_repeats=3,random_state=SEED,n_jobs=-1)
    importance=pd.DataFrame({"feature":FEATURE_COLUMNS,"importance_mean":imp.importances_mean,"importance_std":imp.importances_std}).sort_values("importance_mean",ascending=False)
    joblib.dump(best,ARTIFACT_DIR/"best_model.joblib")
    comparison.to_csv(ARTIFACT_DIR/"model_comparison.csv",index=False)
    importance.to_csv(ARTIFACT_DIR/"permutation_importance.csv",index=False)
    pd.DataFrame(confusion_matrix(yte,pred),index=["actual_no_purchase","actual_purchase"],columns=["predicted_no_purchase","predicted_purchase"]).to_csv(ARTIFACT_DIR/"confusion_matrix.csv")
    (ARTIFACT_DIR/"classification_report.txt").write_text(classification_report(yte,pred,zero_division=0),encoding="utf-8")
    meta={"dataset_rows":int(len(df)),"feature_count":len(FEATURE_COLUMNS),"best_model":best_name,"selection_metric":"PR-AUC with F1 tie-breaker","threshold":0.5,"test_size":0.2,"random_state":SEED,"test_rows":len(yte),"positive_rate_test":float(yte.mean()),"metrics":comparison.iloc[0].to_dict()}
    (ARTIFACT_DIR/"metadata.json").write_text(json.dumps(meta,indent=2,default=float),encoding="utf-8")
    return comparison,meta

def load_artifacts():
    if not (ARTIFACT_DIR/"best_model.joblib").exists():
        train_models()
    return {"model":joblib.load(ARTIFACT_DIR/"best_model.joblib"),"comparison":pd.read_csv(ARTIFACT_DIR/"model_comparison.csv"),"importance":pd.read_csv(ARTIFACT_DIR/"permutation_importance.csv"),"metadata":json.loads((ARTIFACT_DIR/"metadata.json").read_text())}

def predict_session(model,values):
    row=pd.DataFrame([{k:values[k] for k in FEATURE_COLUMNS}])
    p=float(model.predict_proba(row)[0,1])
    return {"probability":p,"prediction":bool(p>=0.5)}

if __name__=="__main__":
    result,meta=train_models()
    print(result.to_string(index=False))
    print("Selected model:",meta["best_model"])

import pandas as pd
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder,OrdinalEncoder
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,precision_recall_curve
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt


data = pd.read_csv("file.csv")


def information_dash_board():
    print(data.head(5).to_string())
    print(data.describe())
    print(data.isna().sum().sum())

def plot_prediction(recall1, precision1, recall2, precision2):
    plt.plot(
        recall1,
        precision1,
        label="Logistic Regression")
    plt.plot(
        recall2,
        precision2,
        label="Random Forest")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.show()


x = data.drop("Neoplasms", axis = 1)
y = data["Neoplasms"]

x_train, x_test, y_train, y_test = train_test_split(x, y ,
                                                    test_size = 0.25 ,
                                                    random_state = 36,
                                                    stratify=y)
numerical_mean_pipeline = Pipeline([("impute", SimpleImputer(strategy = "mean")),
                               ("scaler", StandardScaler())])
numerical_most_pipeline = Pipeline([("impute", SimpleImputer(strategy = "most_frequent")),
                                    ("scaler", StandardScaler())])
categorical_ordinal_pipeline = Pipeline([("impute", SimpleImputer(strategy = "most_frequent")),
                                         ("Ordinal", OrdinalEncoder(handle_unknown = "use_encoded_value",
                                                                   unknown_value=-1))])
categorical_onehot_pipeline = Pipeline([("impute", SimpleImputer(strategy = "most_frequent")),
                                        ("onehot", OneHotEncoder(handle_unknown = "ignore"))])
list_diseases = ["ChestPain", "Breathlessness", "Fatigue", "Hemoptysis", "Hypertension",
                 "Diabetes", "Cough", "Fever", "UnintentionalWeightLoss"]
preprocessor = ColumnTransformer([("numerical 1", numerical_mean_pipeline,["Age"]),
                                  ("numerical 2", numerical_most_pipeline, list_diseases),
                                  ("categorical 1", categorical_ordinal_pipeline, ["SmokingStatus"]),
                                  ("categirical 2", categorical_onehot_pipeline , ["Sex"])])
logistic_pipeline = Pipeline([("preprocessor", preprocessor),
                              ("classifier", LogisticRegression(random_state= 36))])
random_pipeline = Pipeline([("preprocessor", preprocessor),
                            ("classifier", RandomForestClassifier(random_state= 36))])

param_grid_logistic = {"classifier__C" : [0.01, 0.1, 1, 10, 100]}
grid_logis = GridSearchCV(estimator = logistic_pipeline, param_grid = param_grid_logistic ,cv = 5,scoring= "roc_auc")

param_grid_random = {"classifier__n_estimators" : [50, 100, 300, 500],
                     "classifier__max_depth" : [1, 5, 10, 20, None]}
grid_random = GridSearchCV(estimator = random_pipeline, param_grid = param_grid_random ,cv = 5, scoring= "roc_auc")

grid_logis.fit(x_train, y_train)

grid_random.fit(x_train, y_train)

# logisticregression
logis_prediction = grid_logis.predict_proba(x_test)[:,1]
prediction1 = grid_logis.predict(x_test)
# randomtree
random_prediction = grid_random.predict_proba(x_test)[:,1]
prediction2 = grid_random.predict(x_test)


def index_random():
    accuracy = accuracy_score(y_test,prediction2)
    precision = precision_score(y_test,prediction2)
    recall = recall_score(y_test,prediction2)
    f1 = f1_score(y_test,prediction2)
    print("=======  RANDOM FOREST   =======")
    print(f"Accuracy: {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1: {f1}")
    print(f"best_params : {grid_random.best_params_}")
    print(f"best_score : {grid_random.best_score_}")
    print()

def index_logistic():
    accuracy = accuracy_score(y_test,prediction1)
    precision = precision_score(y_test,prediction1)
    recall = recall_score(y_test,prediction1)
    f1 = f1_score(y_test,prediction1)
    print("=======  LOGISTIC REGRESSION   =======")
    print(f"Accuracy: {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1: {f1}")
    print(f"best_params : {grid_logis.best_params_}")
    print(f"best_score : {grid_logis.best_score_}")
    print()

# logisticregression
precision1, recall1, threshold1 = precision_recall_curve(y_test,logis_prediction)
# randomforest
precision2 , recall2 , threshold2 = precision_recall_curve(y_test,random_prediction)

def compare_two_model():
    roc_auc_random = roc_auc_score(y_test,random_prediction)
    roc_auc_logis = roc_auc_score(y_test,logis_prediction)
    print(f"ROC AUC RANDOM FOREST: {roc_auc_random} | ROC AUC LOGISTIC: {roc_auc_logis}")

plot_prediction(recall1, precision1, recall2, precision2)
index_random()
index_logistic()
compare_two_model()


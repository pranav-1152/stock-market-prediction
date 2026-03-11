import pandas as pd
import os
import pickle

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import VotingClassifier

from sklearn.metrics import accuracy_score, confusion_matrix

processed_folder = "data/processed"
model_folder = "models"

os.makedirs(model_folder, exist_ok=True)

accuracy_results = []

for file in os.listdir(processed_folder):

    if file.endswith(".csv"):

        stock_name = file.replace(".csv","")

        print("\n==============================")
        print(f"Training models for {stock_name}")
        print("==============================")

        df = pd.read_csv(f"{processed_folder}/{file}")

        # ------------------------------------------------
        # USE ONLY RECENT DATA (important for stock ML)
        # ------------------------------------------------
        df = df.tail(1200)

        # ------------------------------------------------
        # FEATURES
        # ------------------------------------------------
        features = [
            'Close',
            'MA_7',
            'MA_21',
            'Daily_Return',
            'Volatility',
            'RSI',
            'MACD',
            'MACD_signal',
            'BB_upper',
            'BB_lower',
            'Volume_MA',
            'Momentum',
            'Momentum_5',
            'Momentum_10',
            'Return_5d',
            'Return_10d',
            'Volatility_14',
            'ATR',
            'BB_position',
            'Market_Regime',
            'Volume_Breakout'
        ]

        X = df[features]

        y_trend = df["Trend"]
        y_price = df["Target"]

        # ------------------------------------------------
        # TIME SERIES SPLIT
        # ------------------------------------------------
        tscv = TimeSeriesSplit(n_splits=5)

        rf_scores = []
        svm_scores = []
        dt_scores = []
        gb_scores = []
        ensemble_scores = []

        price_scores = []

        for train_index, test_index in tscv.split(X):

            X_train = X.iloc[train_index]
            X_test = X.iloc[test_index]

            y_train_trend = y_trend.iloc[train_index]
            y_test_trend = y_trend.iloc[test_index]

            y_train_price = y_price.iloc[train_index]
            y_test_price = y_price.iloc[test_index]

            # ------------------------------------------------
            # LINEAR REGRESSION (PRICE)
            # ------------------------------------------------
            price_model = LinearRegression()
            price_model.fit(X_train,y_train_price)

            price_pred = price_model.predict(X_test)

            from sklearn.metrics import r2_score
            price_scores.append(r2_score(y_test_price,price_pred))

            # ------------------------------------------------
            # RANDOM FOREST WITH GRIDSEARCH
            # ------------------------------------------------
            rf_params = {
                "n_estimators":[200,300,400],
                "max_depth":[10,15,20],
                "min_samples_split":[2,5]
            }

            rf_base = RandomForestClassifier(
                random_state=42,
                class_weight="balanced"
            )

            rf_grid = GridSearchCV(
                rf_base,
                rf_params,
                cv=3,
                n_jobs=-1
            )

            rf_grid.fit(X_train,y_train_trend)

            rf_model = rf_grid.best_estimator_

            # ------------------------------------------------
            # OTHER MODELS
            # ------------------------------------------------
            svm_model = SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                probability=True
            )

            dt_model = DecisionTreeClassifier(max_depth=10)

            gb_model = GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05
            )

            svm_model.fit(X_train,y_train_trend)
            dt_model.fit(X_train,y_train_trend)
            gb_model.fit(X_train,y_train_trend)

            # ------------------------------------------------
            # ENSEMBLE MODEL
            # ------------------------------------------------
            ensemble = VotingClassifier(
                estimators=[
                    ("rf",rf_model),
                    ("gb",gb_model),
                    ("svm",svm_model)
                ],
                voting="soft"
            )

            ensemble.fit(X_train,y_train_trend)

            # ------------------------------------------------
            # PREDICTIONS
            # ------------------------------------------------
            rf_pred = rf_model.predict(X_test)
            svm_pred = svm_model.predict(X_test)
            dt_pred = dt_model.predict(X_test)
            gb_pred = gb_model.predict(X_test)
            ensemble_pred = ensemble.predict(X_test)

            rf_scores.append(accuracy_score(y_test_trend,rf_pred))
            svm_scores.append(accuracy_score(y_test_trend,svm_pred))
            dt_scores.append(accuracy_score(y_test_trend,dt_pred))
            gb_scores.append(accuracy_score(y_test_trend,gb_pred))
            ensemble_scores.append(accuracy_score(y_test_trend,ensemble_pred))

        # ------------------------------------------------
        # FINAL ACCURACY
        # ------------------------------------------------
        avg_rf = sum(rf_scores)/len(rf_scores)
        avg_svm = sum(svm_scores)/len(svm_scores)
        avg_dt = sum(dt_scores)/len(dt_scores)
        avg_gb = sum(gb_scores)/len(gb_scores)
        avg_ensemble = sum(ensemble_scores)/len(ensemble_scores)

        avg_price = sum(price_scores)/len(price_scores)

        print("\nMODEL PERFORMANCE")

        print("Price R2:",round(avg_price,3))
        print("RandomForest:",round(avg_rf*100,2),"%")
        print("SVM:",round(avg_svm*100,2),"%")
        print("DecisionTree:",round(avg_dt*100,2),"%")
        print("GradientBoosting:",round(avg_gb*100,2),"%")
        print("Ensemble:",round(avg_ensemble*100,2),"%")

        cm = confusion_matrix(y_test_trend,rf_pred)

        print("\nConfusion Matrix (RF)")
        print(cm)

        # ------------------------------------------------
        # SAVE MODELS
        # ------------------------------------------------
        pickle.dump(price_model,open(f"{model_folder}/{stock_name}_price.pkl","wb"))
        pickle.dump(rf_model,open(f"{model_folder}/{stock_name}_rf.pkl","wb"))
        pickle.dump(svm_model,open(f"{model_folder}/{stock_name}_svm.pkl","wb"))
        pickle.dump(dt_model,open(f"{model_folder}/{stock_name}_dt.pkl","wb"))
        pickle.dump(gb_model,open(f"{model_folder}/{stock_name}_gb.pkl","wb"))
        pickle.dump(ensemble,open(f"{model_folder}/{stock_name}_ensemble.pkl","wb"))

        accuracy_results.append({

            "Stock":stock_name,
            "Price_R2":round(avg_price,3),
            "RandomForest":round(avg_rf*100,2),
            "SVM":round(avg_svm*100,2),
            "DecisionTree":round(avg_dt*100,2),
            "GradientBoosting":round(avg_gb*100,2),
            "Ensemble":round(avg_ensemble*100,2)

        })

accuracy_df = pd.DataFrame(accuracy_results)

accuracy_df.to_csv("models/model_accuracy.csv",index=False)

print("\n================================")
print("ALL STOCK MODELS TRAINED SUCCESSFULLY")
print("================================")
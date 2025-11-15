import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib


url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg','plas','pres','skin','test','mass','pedi','age','class']

df = pd.read_csv(url,names = names)
print(df)

X = df.iloc[:,0:8]
y = df.iloc[:,8]

print(X)
print('***************************')
print(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train,y_train)

print("MODEL HAS BEEN TRAINED")

result = model.score(X_test,y_test)

print(F"MODEL SCORE : {result}")


##saving the model
joblib.dump(model,'diabetes.pkl')

print("MODEL HAS BEEN SAVED")
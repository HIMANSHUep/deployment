import joblib
import pandas as pd

### load our model
model = joblib.load('diabetes.pkl')

new_df = pd.DataFrame({'preg': [0],'plas':[1],'pres':[150],'skin':[50],\
                       'test':[10],'mass':[100],'pedi':[1],'age':[70]})
res = model.predict(new_df)
print(res)
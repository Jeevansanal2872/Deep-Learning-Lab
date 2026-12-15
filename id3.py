import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.preprocessing import LabelEncoder

# 1. Dataset
data = {
    'Outlook': ['Sunny','Sunny','Overcast','Rain','Rain','Rain','Overcast','Sunny','Sunny','Rain','Sunny','Overcast','Overcast','Rain'],
    'Temp':    ['Hot','Hot','Hot','Mild','Cool','Cool','Cool','Mild','Cool','Mild','Mild','Mild','Hot','Mild'],
    'Humidity':['High','High','High','High','Normal','Normal','Normal','High','Normal','Normal','Normal','High','Normal','High'],
    'Wind':    ['Weak','Strong','Weak','Weak','Weak','Strong','Strong','Weak','Weak','Weak','Strong','Strong','Weak','Strong'],
    'Play':    ['No','No','Yes','Yes','Yes','No','Yes','No','Yes','Yes','Yes','Yes','Yes','No']
}
df = pd.DataFrame(data)

# 2. Convert text to numbers
encoders = {}
for col in df.columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop('Play', axis=1)
y = df['Play']

# 3. Train ID3 tree
model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X, y)

# 4. Show tree
print(export_text(model, feature_names=list(X.columns)))
plot_tree(model, feature_names=X.columns, class_names=encoders['Play'].classes_, filled=True)
plt.show()

# 5. Predict new sample
new_sample = pd.DataFrame({
    'Outlook':  encoders['Outlook'].transform(['Sunny']),
    'Temp':     encoders['Temp'].transform(['Cool']),
    'Humidity': encoders['Humidity'].transform(['High']),
    'Wind':     encoders['Wind'].transform(['Strong'])
})
pred = model.predict(new_sample)
print("Prediction:", encoders['Play'].inverse_transform(pred)[0])
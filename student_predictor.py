import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


df = pd.read_csv("StudentsPerformance.csv")
df['avg_score'] = (df['math score'] + df['reading score'] + df['writing score']) / 3
df['passed'] = df['avg_score'].apply(lambda x: 1 if x >= 60 else 0)


df = pd.get_dummies(df, drop_first=True)


X = df.drop(columns=['math score', 'reading score', 'writing score', 'avg_score', 'passed'])
y = df['passed']


scaler = StandardScaler()
X = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


X_train = torch.tensor(X_train).float()
X_test = torch.tensor(X_test).float()
y_train = torch.tensor(y_train.values).float().view(-1, 1)
y_test = torch.tensor(y_test.values).float().view(-1, 1)


class MLP(nn.Module):
    def __init__(self, input_size):
        super(MLP, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)


model = MLP(X_train.shape[1])
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(100):
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


with torch.no_grad():
    preds = model(X_test)
    preds = (preds > 0.5).float()
    acc = accuracy_score(y_test, preds)
    print("Test Accuracy:", acc)

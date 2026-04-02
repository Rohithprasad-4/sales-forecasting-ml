from src.preprocessing import load_data, preprocess_data
from src.features import create_features
from src.models import train_models
from src.evaluation import evaluate_models

# Load and preprocess
df = load_data("data/data.csv")
df = preprocess_data(df)
df = create_features(df)

# Split data
X = df[['day', 'month', 'weekday', 'lag_1', 'lag_2', 'lag_3']]
y = df['Sales']

split = int(len(df) * 0.8)

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Train models
models = train_models(X_train, y_train)

# Evaluate
results = evaluate_models(models, X_test, y_test)

# Print results
for model, metrics in results.items():
    print(f"\n{model}")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.2f}")
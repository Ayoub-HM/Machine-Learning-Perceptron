from neurone import Neurone
from dataset import creer_donnees, diviser_donnees

# Création des données
classe0, classe1 = creer_donnees(100)
X_train, y_train, X_test, y_test = diviser_donnees(classe0, classe1)

# Création et entraînement du neurone
neurone = Neurone()
print("Poids initiaux:", f"w1={neurone.w1:.3f}, w2={neurone.w2:.3f}, b={neurone.b:.3f}")

#neurone.precision(X_train, y_train)
neurone.entrainer(X_train, y_train)


print("Poids finaux:", f"w1={neurone.w1:.3f}, w2={neurone.w2:.3f}, b={neurone.b:.3f}")


# Évaluation
correct = 0
for i in range(len(X_test)):
    x1, x2 = X_test[i]
    if neurone.predire(x1, x2) == y_test[i]:
        correct += 1

precision = correct / len(X_test)
print(f"Précision: {precision*100:.1f}%")